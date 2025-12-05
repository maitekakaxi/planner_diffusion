# 模型评估指南

## 📋 目录
1. [快速开始](#快速开始)
2. [评估脚本使用](#评估脚本使用)
3. [评估指标说明](#评估指标说明)
4. [查看训练指标](#查看训练指标)

---

## 🚀 快速开始

### 评估已保存的模型检查点

```bash
cd /mnt/workspace/Diffusion-Planner

python evaluate_model.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/model_epoch_100_trainloss_0.0680.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --batch_size 32 \
    --num_workers 4 \
    --use_ema \
    --miss_threshold 2.0 \
    --output_file evaluation_results_epoch100.json
```

### 评估最新模型

```bash
python evaluate_model.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --batch_size 32 \
    --use_ema \
    --output_file evaluation_results_latest.json
```

---

## 📊 评估脚本使用

### 参数说明

| 参数 | 必需 | 说明 | 示例 |
|------|------|------|------|
| `--checkpoint` | ✅ | 模型检查点路径 (.pth) | `model_epoch_100.pth` |
| `--args_file` | ✅ | 训练参数文件 (args.json) | `args.json` |
| `--data_dir` | ✅ | 数据目录 | `/mnt/dataset_processed` |
| `--data_list` | ✅ | 数据列表 JSON 文件 | `diffusion_planner_training_local.json` |
| `--device` | ❌ | 设备 (cuda/cpu) | `cuda` (默认) |
| `--batch_size` | ❌ | 批次大小 | `32` (默认) |
| `--num_workers` | ❌ | 数据加载线程数 | `4` (默认) |
| `--use_ema` | ❌ | 使用 EMA 权重 | 标志位 |
| `--miss_threshold` | ❌ | Miss Rate 阈值 (米) | `2.0` (默认) |
| `--max_batches` | ❌ | 最大批次数量 (0=全部) | `0` (默认) |
| `--output_file` | ❌ | 结果保存路径 | `results.json` |

### 示例：快速评估（少量样本）

```bash
# 只评估前 100 个 batch
python evaluate_model.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --max_batches 100 \
    --output_file quick_eval.json
```

### 示例：完整评估

```bash
# 评估所有数据
python evaluate_model.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/latest.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --batch_size 64 \
    --num_workers 8 \
    --use_ema \
    --output_file full_evaluation.json
```

---

## 📈 评估指标说明

### 计算的指标

1. **ADE (Average Displacement Error)**
   - **定义**: 所有时间步的平均 L2 距离
   - **公式**: `ADE = mean(||pred_t - gt_t||_2) for t in [0, T]`
   - **单位**: 米
   - **越小越好**

2. **FDE (Final Displacement Error)**
   - **定义**: 最后一个时间步的 L2 距离
   - **公式**: `FDE = ||pred_T - gt_T||_2`
   - **单位**: 米
   - **越小越好**

3. **Miss Rate**
   - **定义**: 失败率（任何时间步距离超过阈值）
   - **公式**: `Miss Rate = mean(max_t(||pred_t - gt_t||_2) > threshold)`
   - **范围**: [0, 1]
   - **越小越好**

4. **Max Distance**
   - **定义**: 所有样本中的最大距离
   - **单位**: 米

5. **Mean Distance**
   - **定义**: 所有时间步和样本的平均距离
   - **单位**: 米

### 输出示例

```
============================================================
Evaluation Results
============================================================
ADE                 : 0.123456
FDE                 : 0.234567
Miss_Rate           : 0.012345
Max_Distance        : 1.234567
Mean_Distance       : 0.123456
============================================================
```

### 结果文件格式

```json
{
  "checkpoint": "model_epoch_100.pth",
  "num_samples": 10000,
  "metrics": {
    "ADE": 0.123456,
    "FDE": 0.234567,
    "Miss_Rate": 0.012345,
    "Max_Distance": 1.234567,
    "Mean_Distance": 0.123456
  },
  "detailed_metrics": [
    {
      "ADE": 0.123,
      "FDE": 0.234,
      ...
    },
    ...
  ]
}
```

---

## 📉 查看训练指标

### 1. 查看训练日志

```bash
# 实时查看训练日志
tail -f /mnt/workspace/Diffusion-Planner/training.log

# 查看最近的训练损失
tail -100 training.log | grep "epoch train loss"
```

### 2. 使用 TensorBoard

```bash
# 启动 TensorBoard
tensorboard --logdir=/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16/tb --port=6006

# 然后在浏览器打开: http://localhost:6006
```

**可查看的指标**:
- `train_loss/loss`: 总损失
- `train_loss/ego_planning_loss`: Ego 车辆损失
- `train_loss/neighbor_prediction_loss`: 邻居预测损失
- `lr/lr`: 学习率

### 3. 查看已保存的模型

```bash
# 列出所有保存的模型
ls -lh training_log/diffusion-planner-training/2025-11-25-16:24:16/*.pth

# 输出示例:
# -rw-r--r-- 1 root root 123M Nov 25 16:30 model_epoch_20_trainloss_0.1003.pth
# -rw-r--r-- 1 root root 123M Nov 25 16:35 model_epoch_40_trainloss_0.0824.pth
# -rw-r--r-- 1 root root 123M Nov 25 16:40 model_epoch_60_trainloss_0.0753.pth
# ...
```

### 4. 比较不同 epoch 的性能

```bash
# 评估多个检查点
for epoch in 20 40 60 80 100 120; do
    python evaluate_model.py \
        --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/model_epoch_${epoch}_*.pth \
        --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
        --data_dir /mnt/dataset_processed \
        --data_list diffusion_planner_training_local.json \
        --max_batches 100 \
        --output_file eval_epoch_${epoch}.json
done

# 比较结果
for f in eval_epoch_*.json; do
    echo "=== $f ==="
    cat $f | python3 -m json.tool | grep -A 5 "metrics"
done
```

---

## 🎯 评估最佳实践

### 1. 使用验证集

建议使用独立的验证集进行评估，而不是训练集：

```bash
# 如果有验证集
python evaluate_model.py \
    --checkpoint model_epoch_100.pth \
    --args_file args.json \
    --data_dir /mnt/val_dataset \
    --data_list val_data_list.json \
    ...
```

### 2. 使用 EMA 权重

EMA (Exponential Moving Average) 权重通常更稳定：

```bash
python evaluate_model.py \
    --checkpoint model_epoch_100.pth \
    --use_ema \
    ...
```

### 3. 批量评估多个模型

创建评估脚本 `batch_evaluate.sh`:

```bash
#!/bin/bash

CHECKPOINT_DIR="training_log/diffusion-planner-training/2025-11-25-16:24:16"
ARGS_FILE="$CHECKPOINT_DIR/args.json"
DATA_DIR="/mnt/dataset_processed"
DATA_LIST="diffusion_planner_training_local.json"

for checkpoint in $CHECKPOINT_DIR/model_epoch_*.pth; do
    epoch=$(basename $checkpoint | grep -oP 'epoch_\K\d+')
    output="evaluation_epoch_${epoch}.json"
    
    echo "Evaluating epoch $epoch..."
    python evaluate_model.py \
        --checkpoint $checkpoint \
        --args_file $ARGS_FILE \
        --data_dir $DATA_DIR \
        --data_list $DATA_LIST \
        --use_ema \
        --max_batches 200 \
        --output_file $output
done
```

---

## 📊 指标解读

### 典型值范围

| 指标 | 优秀 | 良好 | 一般 | 需要改进 |
|------|------|------|------|----------|
| ADE (m) | < 0.1 | 0.1-0.3 | 0.3-0.5 | > 0.5 |
| FDE (m) | < 0.2 | 0.2-0.5 | 0.5-1.0 | > 1.0 |
| Miss Rate | < 0.01 | 0.01-0.05 | 0.05-0.1 | > 0.1 |

### 训练过程中的指标变化

- **训练初期**: ADE/FDE 较高，Miss Rate 较高
- **训练中期**: 指标快速下降
- **训练后期**: 指标趋于稳定，可能略有波动

### 如果指标不理想

1. **检查数据质量**: 确保数据预处理正确
2. **调整超参数**: 学习率、batch size 等
3. **增加训练时间**: 可能需要更多 epoch
4. **检查模型架构**: 可能需要调整 hidden_dim、depth 等

---

## 🔗 相关文档

- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)
- [训练日志指南](./TRAINING_LOGS_GUIDE.md)
- [训练参数说明](./TRAINING_PARAMETERS.md)

