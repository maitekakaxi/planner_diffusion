# 输入-输出配对数据生成指南

## 📋 需求说明

**目标**: 生成用于强化学习的输入-输出配对数据

**数据内容**:
1. **输入**: 完整的11维格式数据
   - `neighbor_agents_past`: [32, 21, 11] - 完整11维特征
   - `lanes`, `static_objects`, `route_lanes` 等
2. **输出**: 
   - `predicted_trajectory`: [80, 4] - 模型预测的轨迹 (x, y, cos, sin) in ego-centric
   - `ego_future_gt`: [80, 4] - Ground Truth 轨迹 (x, y, cos, sin) in ego-centric

**关键点**:
- 输入数据从数据集读取（已知）
- 输出数据通过模型推理得到（从噪声采样）
- 确保输入-输出一一对应

---

## 🚀 使用方法

### 基本用法

```bash
python generate_input_output_pairs.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --output_dir ./rl_data \
    --batch_size 32 \
    --num_samples 10000 \
    --seed 42
```

### 参数说明

| 参数 | 必需 | 说明 |
|------|------|------|
| `--checkpoint` | ✅ | 模型检查点路径 |
| `--args_file` | ✅ | 训练参数文件 (args.json) |
| `--data_dir` | ✅ | 数据目录（包含 .npz 文件） |
| `--data_list` | ✅ | 数据列表 JSON 文件 |
| `--output_dir` | ✅ | 输出目录 |
| `--device` | ❌ | 设备 (cuda/cpu)，默认 cuda |
| `--batch_size` | ❌ | 批次大小，默认 32 |
| `--num_samples` | ❌ | 生成样本数量 (-1=全部)，默认 -1 |
| `--num_workers` | ❌ | 数据加载工作线程数，默认 4 |
| `--use_ema` | ❌ | 使用 EMA 权重（如果可用） |
| `--seed` | ❌ | 随机种子（确保输出确定性），默认 42 |
| `--max_batches` | ❌ | 最大批次数量 (0=全部)，默认 0 |

---

## 📊 输出数据格式

### 1. `.npz` 格式（主要输出）

**文件**: `input_output_pairs.npz`

**数据结构**:
```python
{
    # 输入数据（未归一化，原始格式）
    'ego_current_state': np.array,          # [N, 10]
    'neighbor_agents_past': np.array,       # [N, 32, 21, 11] - 完整11维！
    'lanes': np.array,                      # [N, 70, 20, 12]
    'lanes_speed_limit': np.array,          # [N, 70, 1]
    'lanes_has_speed_limit': np.array,      # [N, 70, 1]
    'route_lanes': np.array,                # [N, 25, 20, 12]
    'route_lanes_speed_limit': np.array,    # [N, 25, 1]
    'route_lanes_has_speed_limit': np.array, # [N, 25, 1]
    'static_objects': np.array,             # [N, 5, 10]
    
    # 输出数据
    'predicted_trajectory': np.array,        # [N, 80, 4] (x, y, cos, sin) - 模型预测
    'ego_future_gt': np.array,              # [N, 80, 4] (x, y, cos, sin) - Ground Truth
    
    # 元数据（JSON字符串）
    'metadata': str  # JSON字符串，包含每个样本的元数据
}
```

**使用示例**:
```python
import numpy as np
import json

# 加载数据
data = np.load('input_output_pairs.npz')

# 获取输入
neighbor_agents_past = data['neighbor_agents_past']  # [N, 32, 21, 11]
lanes = data['lanes']                                 # [N, 70, 20, 12]
static_objects = data['static_objects']              # [N, 5, 10]

# 获取输出
predicted_trajectories = data['predicted_trajectory']  # [N, 80, 4] - 模型预测
ego_future_gt_trajectories = data['ego_future_gt']    # [N, 80, 4] - Ground Truth

# 获取元数据
metadata = json.loads(data['metadata'].item())  # List[Dict]

# 访问第i个样本
i = 0
input_i = {
    'neighbor_agents_past': neighbor_agents_past[i],  # [32, 21, 11]
    'lanes': lanes[i],                                 # [70, 20, 12]
    'static_objects': static_objects[i],               # [5, 10]
}
predicted_i = predicted_trajectories[i]      # [80, 4] - 模型预测
ground_truth_i = ego_future_gt_trajectories[i]  # [80, 4] - Ground Truth
```

### 2. `.json` 格式（示例，仅前10个样本）

**文件**: `input_output_pairs.json`

用于查看和调试，只包含前10个样本。

### 3. 统计信息

**文件**: `generation_stats.json`

包含数据集的统计信息：
- 样本数量
- 输入输出维度
- 使用的检查点和参数

---

## 🔍 数据流程

### 1. 数据读取

```
数据集 (.npz 文件)
  ↓
Dataset.__getitem__()
  ↓
返回 batch:
  - batch[0]: ego_current_state [B, 10]
  - batch[2]: neighbor_agents_past [B, 32, 21, 11] ← 完整11维！
  - batch[4]: lanes [B, 70, 20, 12]
  - batch[10]: static_objects [B, 5, 10]
  - ...
```

### 2. 模型推理

```
输入数据（从batch读取）
  ↓
归一化 (ObservationNormalizer)
  ↓
模型推理 (Diffusion_Planner)
  ↓
Encoder → 编码特征
  ↓
Decoder → DPM-Solver 采样（从噪声开始）
  ↓
输出: predicted_trajectory [B, 11, 80, 4]
  ↓
只取 ego (P=0): [B, 80, 4]
```

### 3. 数据保存

```
输入（原始，未归一化）+ 输出（模型预测）
  ↓
配对保存
  ↓
.npz 文件
```

---

## ✅ 关键特性

### 1. 确定性输出

通过设置随机种子 (`--seed 42`)，确保：
- 相同输入 → 相同输出
- 可重复生成
- 数据一致性

### 2. 完整11维输入

保存的是**完整的11维格式**：
- `neighbor_agents_past`: [32, 21, 11]
  - 11维 = (x, y, cos, sin, vx, vy, w, l, type(3))
- 未归一化的原始数据

### 3. 模型预测输出

输出是模型通过**扩散采样**生成的轨迹：
- 从纯噪声开始
- 通过 DPM-Solver 迭代去噪
- 最终得到预测轨迹 [80, 4]

---

## 💡 使用场景

### 1. 强化学习数据准备

```python
# 加载数据
data = np.load('input_output_pairs.npz')

# 用于强化学习训练
for i in range(len(data['predicted_trajectory'])):
    observation = {
        'neighbor_agents_past': data['neighbor_agents_past'][i],
        'lanes': data['lanes'][i],
        'static_objects': data['static_objects'][i],
    }
    expert_action = data['predicted_trajectory'][i]  # 专家轨迹
    
    # 用于模仿学习或强化学习
    # ...
```

### 2. 数据验证

```python
# 验证输入输出对应关系
data = np.load('input_output_pairs.npz')
metadata = json.loads(data['metadata'].item())

for i, meta in enumerate(metadata):
    print(f"Sample {i}: {meta['data_file']}")
    print(f"  Input shape: {data['neighbor_agents_past'][i].shape}")
    print(f"  Output shape: {data['predicted_trajectory'][i].shape}")
```

---

## 🎯 完整示例

### 生成数据

```bash
python generate_input_output_pairs.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --output_dir ./rl_data \
    --batch_size 64 \
    --num_samples 50000 \
    --seed 42 \
    --use_ema
```

### 使用数据

```python
import numpy as np
import json

# 加载数据
data = np.load('./rl_data/input_output_pairs.npz')

# 获取数据
N = len(data['predicted_trajectory'])
print(f"数据集大小: {N}")

# 输入数据
neighbor_agents_past = data['neighbor_agents_past']  # [N, 32, 21, 11]
lanes = data['lanes']                                 # [N, 70, 20, 12]
static_objects = data['static_objects']               # [N, 5, 10]

# 输出数据
predicted_trajectories = data['predicted_trajectory']  # [N, 80, 4] - 模型预测
ego_future_gt_trajectories = data['ego_future_gt']    # [N, 80, 4] - Ground Truth

# 用于强化学习
for i in range(N):
    # 观察（输入）
    observation = {
        'neighbor_agents_past': neighbor_agents_past[i],  # [32, 21, 11]
        'lanes': lanes[i],                                  # [70, 20, 12]
        'static_objects': static_objects[i],               # [5, 10]
    }
    
    # 模型预测的轨迹（可用于模仿学习）
    predicted_trajectory = predicted_trajectories[i]  # [80, 4] (x, y, cos, sin)
    
    # Ground Truth 轨迹（可用于评估或作为专家演示）
    ground_truth_trajectory = ego_future_gt_trajectories[i]  # [80, 4] (x, y, cos, sin)
    
    # 使用这些数据进行强化学习训练
    # 可以选择使用 predicted_trajectory 或 ground_truth_trajectory
    # ...
```

---

## 📝 注意事项

1. **随机种子**: 使用 `--seed` 确保输出确定性
2. **数据格式**: 输入是未归一化的原始数据，输出是模型预测的轨迹
3. **内存使用**: 大数据集可能需要大量内存，建议分批处理
4. **文件大小**: `.npz` 文件可能很大，确保有足够的磁盘空间

---

## 🔗 相关文档

- `MODEL_DATA_FLOW_ANALYSIS.md`: 数据流分析
- `DIMENSION_REDUCTION_ANALYSIS.md`: 维度变化分析
- `TRAJECTORY_FORMAT_EXPLANATION.md`: 轨迹格式说明

