# 轨迹格式详解

## 📋 概述

本文档详细说明 Diffusion-Planner 中轨迹的格式，包括：
- 数据集中存储的格式（.npz 文件）
- 训练时的格式转换
- 评估时的输入输出格式
- 坐标系统（ego-centric vs absolute）
- Heading 表示（角度 vs cos/sin）

---

## 🗂️ 1. 数据集中存储的格式 (.npz 文件)

### 文件结构

每个 `.npz` 文件包含以下键：

```python
{
    'ego_current_state': np.array,      # [11] 当前ego状态
    'ego_agent_future': np.array,       # [T, 3] 未来轨迹 (x, y, heading)
    'neighbor_agents_past': np.array,   # [N, T_past, 3] 邻居车辆历史
    'neighbor_agents_future': np.array, # [N, T_future, 3] 邻居车辆未来
    'lanes': np.array,                 # [M, L, 12] 车道信息
    'lanes_speed_limit': np.array,      # [M, L] 速度限制
    'lanes_has_speed_limit': np.array,  # [M, L] 是否有速度限制
    'route_lanes': np.array,            # [R, L, 12] 路径车道
    'route_lanes_speed_limit': np.array,# [R, L] 路径速度限制
    'route_lanes_has_speed_limit': np.array, # [R, L] 路径是否有速度限制
    'static_objects': np.array,         # [S, 10] 静态物体
    ...
}
```

### 真实轨迹格式

**`ego_agent_future`**: `[T, 3]` 形状的 numpy 数组

- **T**: 未来时间步数（默认 80，对应 8 秒，每步 0.1 秒）
- **3**: `[x, y, heading]`
  - `x`: x 坐标（米，**ego-centric 坐标系**）
  - `y`: y 坐标（米，**ego-centric 坐标系**）
  - `heading`: 朝向角度（弧度，**ego-centric 坐标系**）

**关键特性**:
- ✅ **Ego-centric 坐标系**: 以当前 ego 车辆位置为原点
- ✅ **Heading 是角度**: 直接存储弧度值，不是 cos/sin
- ✅ **归一化前**: 数据尚未归一化

**示例**:
```python
ego_agent_future = np.array([
    [1.0, 0.0, 0.1],    # t=0: 前进1米，y=0，heading=0.1弧度
    [2.0, 0.1, 0.15],   # t=1: 前进2米，y=0.1，heading=0.15弧度
    [3.0, 0.3, 0.2],    # t=2: 前进3米，y=0.3，heading=0.2弧度
    ...
], dtype=np.float32)  # shape: [80, 3]
```

---

## 🔄 2. 训练时的格式转换

### 步骤 1: 数据集加载

**位置**: `dataset.py::__getitem__()`

```python
data = opendata(os.path.join(self.data_dir, self.data_list[idx]))

ego_agent_future = data['ego_agent_future']  # [T, 3] (x, y, heading)
```

**格式**: `[T, 3]` - `(x, y, heading)` 在 ego-centric 坐标系中

### 步骤 2: Heading 转换为 cos/sin

**位置**: `train_epoch.py` 第 66-75 行

```python
# 从 [T, 3] (x, y, heading) 转换为 [T, 4] (x, y, cos, sin)
ego_future = torch.cat([
    ego_future[..., :2],  # [T, 2] (x, y)
    torch.stack([
        ego_future[..., 2].cos(),  # [T] cos(heading)
        ego_future[..., 2].sin()   # [T] sin(heading)
    ], dim=-1)  # [T, 2] (cos, sin)
], dim=-1)  # [T, 4] (x, y, cos, sin)
```

**转换原因**:
- 模型使用 `cos/sin` 表示 heading，避免角度周期性边界问题
- 更利于神经网络学习

**转换后格式**: `[B, T, 4]` - `(x, y, cos, sin)`

### 步骤 3: 归一化

**位置**: `loss.py` 第 36 行

```python
all_gt = torch.cat([
    current_states[:, :, None, :],  # [B, P, 1, 4] 当前状态
    norm(gt_future)                  # [B, P, T, 4] 归一化的未来轨迹
], dim=2)
```

**归一化器**: `StateNormalizer`
- 使用 `normalization.json` 中的均值和标准差
- 对 `(x, y, cos, sin)` 分别归一化

---

## 🔍 3. 评估时的输入输出格式

### 输入格式

**从数据集加载** (`evaluate_model.py` 第 164 行):

```python
ego_future_gt = batch[1].to(config.device)  # [B, T, 3] (x, y, heading)
```

**格式**: `[B, T, 3]` - `(x, y, heading)` 在 ego-centric 坐标系中

### 格式转换

**转换为 cos/sin** (`evaluate_model.py` 第 167-173 行):

```python
ego_future_gt = torch.cat([
    ego_future_gt[..., :2],  # [B, T, 2] (x, y)
    torch.stack([
        ego_future_gt[..., 2].cos(),  # [B, T] cos(heading)
        ego_future_gt[..., 2].sin()   # [B, T] sin(heading)
    ], dim=-1)  # [B, T, 2] (cos, sin)
], dim=-1)  # [B, T, 4] (x, y, cos, sin)
```

**转换后**: `[B, T, 4]` - `(x, y, cos, sin)`

### 模型输出格式

**模型推理** (`evaluate_model.py` 第 179-183 行):

```python
_, outputs = model(inputs)
predictions = outputs['prediction']  # [B, P, T, 4]

# 只取 ego 车辆的预测 (P=0)
ego_predictions = predictions[:, 0, :, :]  # [B, T, 4] (x, y, cos, sin)
```

**格式**: `[B, T, 4]` - `(x, y, cos, sin)` 在 ego-centric 坐标系中

**关键点**:
- ✅ 模型输出已经是**反归一化后**的
- ✅ 在 **ego-centric 坐标系**中
- ✅ 格式为 `(x, y, cos, sin)`

### 评估计算

**计算指标** (`evaluate_model.py` 第 190 行):

```python
batch_metrics = compute_metrics(ego_predictions, ego_future_gt, args.miss_threshold)
```

**输入**:
- `ego_predictions`: `[B, T, 4]` - `(x, y, cos, sin)`
- `ego_future_gt`: `[B, T, 4]` - `(x, y, cos, sin)`

**compute_metrics 内部** (`evaluate_model.py` 第 35-36 行):

```python
# 只使用 x, y 坐标计算距离（忽略 cos, sin）
pred_xy = predictions[..., :2]  # [B, T, 2] (x, y)
target_xy = targets[..., :2]   # [B, T, 2] (x, y)

# 计算 L2 距离
distances = torch.norm(pred_xy - target_xy, dim=-1)  # [B, T]
```

**关键**: 评估时**只使用 x, y 坐标**，忽略 heading（cos, sin）

---

## 📊 4. 坐标系统

### Ego-centric 坐标系

**定义**: 以当前 ego 车辆位置为原点

**特点**:
- 原点: 当前 ego 车辆位置 `(0, 0)`
- x 轴: 车辆前进方向
- y 轴: 车辆左侧方向
- heading: 相对于车辆初始朝向的角度

**优势**:
- 相对位置更稳定
- 减少绝对坐标的数值范围
- 更适合神经网络学习

**示例**:
```
绝对坐标: ego 在 (100, 50)，heading=π/4
Ego-centric: 所有位置相对于 (0, 0)，heading 相对于 0
```

### 绝对坐标系

**定义**: 全局地图坐标系

**特点**:
- 原点: 地图原点
- x, y: 全局坐标（米）
- heading: 全局朝向角度

**使用场景**:
- 可视化
- 与地图对齐
- 闭环仿真

---

## 🔄 5. Heading 表示

### 角度表示 (Angle)

**格式**: 弧度值（radians）

**范围**: `[-π, π]` 或 `[0, 2π]`

**存储位置**:
- `.npz` 文件中的 `ego_agent_future[:, 2]`
- 数据集加载后的 `ego_future_gt[..., 2]`

**示例**:
```python
heading = 0.1      # 约 5.7 度
heading = 1.57     # 约 90 度
heading = 3.14     # 约 180 度
```

### Cos/Sin 表示

**格式**: `(cos(heading), sin(heading))`

**范围**: `cos ∈ [-1, 1]`, `sin ∈ [-1, 1]`

**使用位置**:
- 模型输入/输出
- 训练时的损失计算
- 评估时的格式转换

**转换**:
```python
cos = torch.cos(heading)  # [B, T]
sin = torch.sin(heading)  # [B, T]
```

**优势**:
- 避免角度周期性边界问题（0 和 2π 相邻）
- 更利于神经网络学习
- 数值更稳定

---

## 📝 6. 完整数据流

### 训练时

```
.npz 文件
  ↓
ego_agent_future: [T, 3] (x, y, heading) - ego-centric
  ↓
Dataset.__getitem__()
  ↓
batch[1]: [B, T, 3] (x, y, heading) - ego-centric
  ↓
train_epoch.py: heading → cos/sin
  ↓
ego_future: [B, T, 4] (x, y, cos, sin) - ego-centric
  ↓
归一化 (StateNormalizer)
  ↓
模型输入: [B, T, 4] (x, y, cos, sin) - 归一化后
```

### 评估时

```
.npz 文件
  ↓
ego_agent_future: [T, 3] (x, y, heading) - ego-centric
  ↓
Dataset.__getitem__()
  ↓
batch[1]: [B, T, 3] (x, y, heading) - ego-centric
  ↓
evaluate_model.py: heading → cos/sin
  ↓
ego_future_gt: [B, T, 4] (x, y, cos, sin) - ego-centric
  ↓
模型推理
  ↓
ego_predictions: [B, T, 4] (x, y, cos, sin) - ego-centric, 反归一化后
  ↓
compute_metrics(): 只使用 x, y
  ↓
ADE, FDE, Miss Rate
```

---

## 🎯 7. 关键格式总结

### 真实轨迹 (Ground Truth)

| 位置 | 格式 | 坐标系 | 说明 |
|------|------|--------|------|
| `.npz` 文件 | `[T, 3]` | Ego-centric | `(x, y, heading)` |
| Dataset 输出 | `[B, T, 3]` | Ego-centric | `(x, y, heading)` |
| 训练时 | `[B, T, 4]` | Ego-centric | `(x, y, cos, sin)` |
| 评估时 | `[B, T, 4]` | Ego-centric | `(x, y, cos, sin)` |

### 模型预测

| 位置 | 格式 | 坐标系 | 说明 |
|------|------|--------|------|
| 模型输出 | `[B, P, T, 4]` | Ego-centric | `(x, y, cos, sin)`，反归一化后 |
| 评估使用 | `[B, T, 4]` | Ego-centric | `(x, y, cos, sin)`，P=0 |

### 评估计算

| 输入 | 格式 | 使用部分 |
|------|------|---------|
| predictions | `[B, T, 4]` | `[..., :2]` (x, y) |
| targets | `[B, T, 4]` | `[..., :2]` (x, y) |
| 输出 | 标量 | ADE, FDE, Miss Rate |

---

## 💡 8. 常见问题

### Q1: 为什么使用 ego-centric 坐标系？

**A**: 
- 相对位置更稳定
- 减少数值范围
- 更适合神经网络学习
- 与训练数据一致

### Q2: 为什么 heading 要转换为 cos/sin？

**A**:
- 避免角度周期性边界问题（0 和 2π 相邻）
- 更利于神经网络学习
- 数值更稳定

### Q3: 评估时为什么只使用 x, y？

**A**:
- ADE/FDE 是位置误差指标
- Heading 误差单独评估（如果需要）
- 与标准评估协议一致

### Q4: 如何转换为绝对坐标？

**A**: 使用 `convert_to_absolute_coordinates()` 函数（在 `generate_trajectories_for_il.py` 中）

```python
def convert_to_absolute_coordinates(trajectories, ego_current_states):
    # 提取 ego 初始位置和朝向
    ego_x = ego_current_states[:, 0:1]
    ego_y = ego_current_states[:, 1:2]
    ego_heading = ego_current_states[:, 2:3]
    
    # 旋转相对坐标到绝对坐标
    abs_x = ego_x + rel_x * cos_h - rel_y * sin_h
    abs_y = ego_y + rel_x * sin_h + rel_y * cos_h
    abs_heading = ego_heading + rel_heading
    
    return absolute_trajectories
```

---

## 📚 相关代码位置

| 功能 | 文件 | 行数 |
|------|------|------|
| **数据集加载** | `dataset.py` | 17-51 |
| **Heading 转换** | `train_epoch.py` | 66-75 |
| **评估格式转换** | `evaluate_model.py` | 167-173 |
| **指标计算** | `evaluate_model.py` | 22-57 |
| **坐标转换** | `generate_trajectories_for_il.py` | 91-131 |

---

## 📝 总结

### 关键格式

1. **真实轨迹**: `[T, 3]` → `(x, y, heading)` - ego-centric
2. **训练格式**: `[B, T, 4]` → `(x, y, cos, sin)` - ego-centric, 归一化
3. **模型输出**: `[B, T, 4]` → `(x, y, cos, sin)` - ego-centric, 反归一化
4. **评估计算**: 只使用 `(x, y)` 计算距离

### 坐标系统

- **训练/评估**: Ego-centric（相对坐标）
- **可视化/仿真**: Absolute（绝对坐标）

### Heading 表示

- **存储**: 角度（弧度）
- **模型**: cos/sin
- **评估**: 忽略（只计算位置误差）

