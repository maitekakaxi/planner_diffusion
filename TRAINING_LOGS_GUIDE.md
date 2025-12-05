# 训练日志和模型保存位置指南

## 📍 当前训练会话

**训练时间戳**: `2025-11-25-16:24:16`  
**保存根目录**: `/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/`

---

## 📋 1. 训练日志位置

### 1.1 主训练日志（标准输出）
```bash
/mnt/workspace/Diffusion-Planner/training.log
```
- **内容**: 所有训练过程的实时输出
- **查看方式**: 
  ```bash
  tail -f /mnt/workspace/Diffusion-Planner/training.log
  ```

### 1.2 详细训练日志目录
```
./training_log/diffusion-planner-training/{时间戳}/
```
当前路径：
```
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/
```

#### 目录结构：
```
training_log/diffusion-planner-training/2025-11-25-16:24:16/
├── args.json                    # 训练参数配置（完整）
├── tb/                          # TensorBoard 日志
│   └── events.out.tfevents.*    # TensorBoard 事件文件
└── wandb/                       # WandB 日志（离线模式）
    └── offline-run-*/
        ├── logs/
        │   ├── debug.log        # WandB 调试日志
        │   └── debug-internal.log
        └── files/
```

### 1.3 TensorBoard 日志
```bash
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/tb/
```
- **查看方式**:
  ```bash
  tensorboard --logdir=/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/tb
  ```

### 1.4 WandB 日志（离线模式）
```bash
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/wandb/
```
- **注意**: 当前设置为离线模式（`use_wandb: false`）
- **同步到云端**: 
  ```bash
  cd /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/
  wandb sync wandb/offline-run-*/
  ```

---

## 🔧 2. 训练参数保存位置

### 2.1 完整训练参数
```bash
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json
```

**包含内容**:
- 数据路径和配置
- 模型架构参数（encoder_depth, decoder_depth, hidden_dim等）
- 训练超参数（batch_size, learning_rate, train_epochs等）
- 优化器配置
- 归一化参数（state_normalizer, observation_normalizer）
- 所有其他训练配置

**查看方式**:
```bash
cat /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json | python3 -m json.tool | less
```

---

## 💾 3. 模型检查点保存位置

### 3.1 保存规则
- **保存频率**: 每 `save_utd` 个 epoch 保存一次（当前为每 20 个 epoch）
- **保存位置**: `{save_path}/`

### 3.2 模型文件命名
```
model_epoch_{epoch+1}_trainloss_{train_loss:.4f}.pth
latest.pth
```

**示例**:
```
model_epoch_20_trainloss_3.2456.pth
model_epoch_40_trainloss_2.1234.pth
...
latest.pth  # 始终指向最新的检查点
```

### 3.3 当前训练会话的模型保存路径
```bash
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/
```

**注意**: 模型文件会在第 20、40、60... 个 epoch 时自动保存。

### 3.4 模型检查点内容
每个 `.pth` 文件包含：
- `epoch`: 训练轮数
- `model`: 模型权重（state_dict）
- `ema_state_dict`: EMA 模型权重
- `optimizer`: 优化器状态
- `schedule`: 学习率调度器状态
- `loss`: 训练损失
- `wandb_id`: WandB 运行 ID

---

## 📊 4. 查看训练进度

### 4.1 实时查看训练日志
```bash
tail -f /mnt/workspace/Diffusion-Planner/training.log
```

### 4.2 查看已保存的模型
```bash
ls -lh /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/*.pth
```

### 4.3 查看训练参数
```bash
cat /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json | jq '.batch_size, .learning_rate, .train_epochs'
```

### 4.4 使用 TensorBoard 可视化
```bash
tensorboard --logdir=/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/tb --port=6006
```

---

## 🔄 5. 恢复训练

### 5.1 从检查点恢复
修改 `torch_run.sh` 或直接运行：
```bash
--resume_model_path /mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth
```

---

## 📝 6. 历史训练记录

所有历史训练记录都保存在：
```bash
/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/
```

每个子目录以时间戳命名，格式：`YYYY-MM-DD-HH:MM:SS`

---

## 🎯 快速参考

| 项目 | 路径 |
|------|------|
| **主日志** | `/mnt/workspace/Diffusion-Planner/training.log` |
| **训练参数** | `./training_log/diffusion-planner-training/{时间戳}/args.json` |
| **模型检查点** | `./training_log/diffusion-planner-training/{时间戳}/*.pth` |
| **TensorBoard** | `./training_log/diffusion-planner-training/{时间戳}/tb/` |
| **WandB日志** | `./training_log/diffusion-planner-training/{时间戳}/wandb/` |

---

## 📌 当前训练会话信息

- **开始时间**: 2025-11-25 16:24:16
- **保存目录**: `/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/`
- **数据路径**: `/mnt/dataset_processed`（本地存储）
- **总轮数**: 500 epochs
- **保存频率**: 每 20 个 epoch
- **预计首次保存**: Epoch 20（约在训练开始后一段时间）

