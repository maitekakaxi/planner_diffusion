# 使用 Diffusion-Planner 生成轨迹用于模仿学习和强化学习

## 📋 概述

本文档说明如何使用训练好的 Diffusion-Planner 模型生成轨迹数据，用于后续的：
- **模仿学习 (Imitation Learning)**: BC (Behavioral Cloning)、GAIL 等
- **强化学习 (RL)**: 作为专家演示数据、预训练等
- **轨迹分析**: 研究模型行为、可视化等

---

## 🎯 应用场景

### 1. 模仿学习 (Imitation Learning)

**目标**: 让 RL 智能体学习 Diffusion-Planner 的规划策略

**流程**:
```
Diffusion-Planner (专家) 
  → 生成轨迹数据 
  → 模仿学习算法 (BC/GAIL) 
  → RL 策略网络
```

**优势**:
- Diffusion-Planner 已经过大量数据训练，规划质量高
- 可以作为 RL 的起点，加速训练
- 提供多样化的专家演示

### 2. 强化学习预训练

**目标**: 用生成的轨迹预训练 RL 策略网络

**流程**:
```
Diffusion-Planner 轨迹 
  → 预训练 RL 策略 
  → 在线 RL 微调
```

**优势**:
- 避免从零开始训练
- 提供良好的初始策略
- 减少探索时间

### 3. 混合训练

**目标**: 结合监督学习和强化学习

**流程**:
```
Diffusion-Planner 轨迹 (监督学习)
  ↓
RL 策略 (强化学习)
  ↓
在线交互 + 离线学习
```

---

## 🔧 使用方法

### 快速开始

```bash
python generate_trajectories_for_il.py \
    --checkpoint /path/to/model.pth \
    --args_file /path/to/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list /mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json \
    --output_dir /mnt/workspace/Diffusion-Planner/generated_trajectories \
    --batch_size 32 \
    --num_samples 10000 \
    --output_format imitation_learning
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--checkpoint` | 模型检查点路径 | 必需 |
| `--args_file` | 训练参数文件 (args.json) | 必需 |
| `--data_dir` | 数据目录（.npz 文件） | 必需 |
| `--data_list` | 数据列表 JSON 文件 | 必需 |
| `--output_dir` | 输出目录 | 必需 |
| `--batch_size` | 批次大小 | 32 |
| `--num_samples` | 生成轨迹数量（-1=全部） | -1 |
| `--output_format` | 输出格式 | `imitation_learning` |
| `--use_ema` | 使用 EMA 权重 | False |
| `--device` | 设备 (cuda/cpu) | `cuda` |

---

## 📊 输出格式

### 1. 模仿学习格式 (`imitation_learning`)

**文件**: `trajectories_for_il.json` 或 `trajectories_for_il.pkl`

**结构**:
```json
[
  {
    "initial_state": {
      "ego_position": [x, y],
      "ego_heading": θ,
      "neighbor_agents": [...],
      "lanes": [...]
    },
    "trajectory": {
      "positions": [[x1, y1], [x2, y2], ...],  // [T, 2]
      "headings": [θ1, θ2, ...]                // [T]
    },
    "actions": [
      {
        "velocity": v,
        "steering_angle": δ,
        "next_position": [x, y],
        "next_heading": θ
      },
      ...
    ],
    "metadata": {
      "batch_idx": 0,
      "sample_idx": 0,
      "data_file": "path/to/data.npz"
    }
  },
  ...
]
```

**用途**:
- 直接用于 BC (Behavioral Cloning)
- 用于 GAIL 的专家演示
- 用于其他模仿学习算法

### 2. 绝对坐标格式 (`absolute`)

**文件**: `trajectories.npz`

**结构**:
```python
{
    'trajectories': np.array,  # [N, T, 3] (x, y, heading) in absolute coordinates
    'metadata': List[Dict]     # 每个轨迹的元数据
}
```

**用途**:
- 轨迹可视化
- 轨迹分析
- 自定义处理

### 3. Ego-centric 格式 (`ego_centric`)

**文件**: `trajectories.npz`

**结构**:
```python
{
    'trajectories': np.array,  # [N, T, 3] (x, y, heading) in ego-centric coordinates
    'metadata': List[Dict]
}
```

**用途**:
- 相对坐标分析
- 与训练数据格式一致

---

## 🔄 数据流程

### 输入数据

从预处理好的 `.npz` 文件加载：
- `ego_current_state`: [3] (x, y, heading)
- `neighbor_agents_past`: [N, T_past, 3]
- `lanes`: [M, L, 3]
- `route_lanes`: [R, L, 3]
- 等...

### 模型推理

```
输入数据
  ↓
归一化 (ObservationNormalizer)
  ↓
Encoder → 编码特征
  ↓
Decoder → DPM-Solver 采样
  ↓
输出: predictions [B, P, T, 4] (x, y, cos, sin) in ego-centric
```

### 输出处理

```
模型输出 (ego-centric)
  ↓
转换为绝对坐标（可选）
  ↓
提取动作序列（速度、转向角）
  ↓
格式化（模仿学习格式）
  ↓
保存
```

---

## 💡 使用示例

### 示例 1: 生成 10,000 条轨迹用于 BC

```bash
python generate_trajectories_for_il.py \
    --checkpoint /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list /mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json \
    --output_dir /mnt/workspace/Diffusion-Planner/trajectories_for_bc \
    --num_samples 10000 \
    --output_format imitation_learning \
    --batch_size 64
```

### 示例 2: 生成所有轨迹用于 GAIL

```bash
python generate_trajectories_for_il.py \
    --checkpoint /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list /mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json \
    --output_dir /mnt/workspace/Diffusion-Planner/trajectories_for_gail \
    --num_samples -1 \
    --output_format imitation_learning \
    --use_ema
```

### 示例 3: 在 Python 中使用生成的轨迹

```python
import pickle
import json

# 加载轨迹数据
with open('trajectories_for_il.pkl', 'rb') as f:
    trajectories = pickle.load(f)

# 用于 BC 训练
for traj in trajectories:
    initial_state = traj['initial_state']
    actions = traj['actions']
    
    # 训练 BC 模型
    for action in actions:
        state = ...  # 构建当前状态
        action_pred = bc_model(state)
        loss = criterion(action_pred, action)
        ...

# 用于 GAIL
expert_trajectories = trajectories
# 训练判别器和生成器
...
```

---

## 🔍 关键代码解析

### 1. 轨迹生成

```python
def generate_trajectory_batch(model, inputs, config, device):
    """生成一批轨迹"""
    model.eval()
    with torch.no_grad():
        # 归一化输入
        normalized_inputs = config.observation_normalizer(inputs)
        
        # 模型推理（自动采样）
        _, outputs = model(normalized_inputs)
        
        # 提取预测轨迹: [B, P, T, 4]
        predictions = outputs['prediction']
        
        # 只取 ego 车辆的预测 (P=0)
        ego_trajectories = predictions[:, 0, :, :].cpu().numpy()
        
        return ego_trajectories
```

**关键点**:
- 模型自动执行采样（`model.eval()` 模式）
- 输出已经是反归一化后的 ego-centric 坐标
- 形状: `[B, T, 4]` (x, y, cos, sin)

### 2. 坐标转换

```python
def convert_to_absolute_coordinates(trajectories, ego_current_states):
    """将 ego-centric 坐标转换为绝对坐标"""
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

### 3. 动作提取

```python
# 计算速度（位移/时间步）
dt = 0.1  # 每个时间步 0.1 秒
dx = traj[t+1, 0] - traj[t, 0]
dy = traj[t+1, 1] - traj[t, 1]
velocity = np.sqrt(dx**2 + dy**2) / dt

# 计算转向角（heading 变化）
dheading = traj[t+1, 2] - traj[t, 2]
dheading = np.arctan2(np.sin(dheading), np.cos(dheading))  # 归一化到 [-π, π]
```

---

## 🎓 与模仿学习/RL 的集成

### BC (Behavioral Cloning)

```python
# 使用生成的轨迹训练 BC
for traj in trajectories:
    state = traj['initial_state']
    for action in traj['actions']:
        # 状态: 观察（ego, 邻居, 地图等）
        # 动作: velocity, steering_angle
        bc_model.train(state, action)
```

### GAIL (Generative Adversarial Imitation Learning)

```python
# 专家演示数据
expert_trajectories = trajectories

# 训练判别器
for expert_traj in expert_trajectories:
    expert_reward = discriminator(expert_traj)
    loss_d = -expert_reward.mean()

# 训练生成器（RL 策略）
for policy_traj in policy_trajectories:
    policy_reward = discriminator(policy_traj)
    loss_g = -policy_reward.mean()
```

### 预训练 RL 策略

```python
# 1. 用生成的轨迹预训练
for traj in trajectories:
    state = traj['initial_state']
    action = traj['actions'][0]
    # 监督学习损失
    loss = mse_loss(rl_policy(state), action)

# 2. 在线 RL 微调
# 使用 PPO, SAC 等算法继续训练
```

---

## 📈 性能优化

### 1. 批量生成

```bash
# 使用较大的 batch_size
--batch_size 64  # 或更大，取决于 GPU 内存
```

### 2. 并行处理

```bash
# 使用多个数据加载线程
--num_workers 8
```

### 3. 限制生成数量

```bash
# 只生成需要的数量
--num_samples 10000  # 而不是全部 1,000,000
--max_batches 100    # 限制批次数量
```

---

## ⚠️ 注意事项

1. **坐标系统**
   - 模型输出是 **ego-centric** 坐标
   - 需要绝对坐标时，使用 `convert_to_absolute_coordinates()`

2. **时间步长**
   - 默认每个时间步 0.1 秒
   - 总时长 8 秒（80 个时间步）
   - 可在 `args.json` 中查看 `future_len` 和 `time_horizon`

3. **数据格式**
   - 确保使用与训练时相同的数据格式
   - 检查归一化参数是否正确

4. **模型模式**
   - 必须使用 `model.eval()` 模式
   - 否则会进入训练模式，不会采样

---

## 🔗 相关文档

- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)
- [推理与采样流程](./INFERENCE_AND_SAMPLING_FLOW.md)
- [评估指南](./EVALUATION_GUIDE.md)

---

## 📝 总结

使用 `generate_trajectories_for_il.py` 脚本，你可以：

1. ✅ 从训练好的模型生成高质量轨迹
2. ✅ 格式化为适合模仿学习的格式
3. ✅ 提取动作序列（速度、转向角）
4. ✅ 批量处理大量数据
5. ✅ 保存为多种格式（JSON, Pickle, NPZ）

这些轨迹可以用于：
- BC (Behavioral Cloning)
- GAIL (Generative Adversarial Imitation Learning)
- RL 预训练
- 轨迹分析和可视化

