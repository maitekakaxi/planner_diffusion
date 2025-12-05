# 训练配置总结

## ✅ 配置状态：已完成

所有训练配置已完成，可以开始训练。

## 📋 配置详情

### 1. Python 环境
- **路径**: `/root/miniconda3/envs/diffusion_planner/bin/python`
- **版本**: Python 3.9.25
- **环境**: diffusion_planner (conda)

### 2. 依赖检查
- ✅ torch 2.0.0+cu118
- ✅ CUDA 可用
- ✅ GPU 数量: 2

### 3. 数据配置
- **数据目录**: `/mnt/data/nuplan_dataset`
- **数据列表文件**: `/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json`
- **数据文件数**: 1,000,000 个 .npz 文件
- **JSON 文件大小**: 46 MB

### 4. GPU 配置
- **GPU 数量**: 2 个 NVIDIA L20X (每个 143GB 显存)
- **CUDA_VISIBLE_DEVICES**: 0,1
- **分布式进程数**: 2 (--nproc-per-node 2)

### 5. 训练优化配置（针对 OSS）
- **num_workers**: 2 (减少并发，避免 OSS 性能问题)
- **pin_memory**: False (关闭，减少内存占用)

## 🚀 开始训练

当您准备好开始训练时，运行：

```bash
cd /mnt/workspace/Diffusion-Planner
chmod +x torch_run.sh
./torch_run.sh
```

## 📊 训练参数（默认值）

如果需要调整，可以在 `torch_run.sh` 中添加参数：

- `--train_epochs 500`: 训练轮数
- `--batch_size 2048`: 批次大小（会分配到各 GPU）
- `--learning_rate 5e-4`: 学习率
- `--save_utd 20`: 每 20 个 epoch 保存一次模型
- `--num_workers 2`: DataLoader workers（已优化为 2）
- `--no-pin-mem`: 关闭 pin_memory（已优化）

## 📁 输出位置

训练日志和模型将保存在：
```
{当前目录}/training_log/diffusion-planner-training/{时间戳}/
```

包含：
- `model_epoch_{epoch}_trainloss_{loss}.pth`: 每个保存点的模型
- `latest.pth`: 最新模型
- `args.json`: 训练参数配置

## ⚠️ 注意事项

1. **OSS 性能**: 数据在 OSS 上，已优化 `num_workers` 为 2
2. **GPU 显存**: 每个 GPU 有 143GB 显存，应该足够
3. **训练时间**: 100 万条数据，预计需要较长时间
4. **监控**: 可以使用 `nvidia-smi` 监控 GPU 使用情况

## 🔍 验证配置

随时可以运行配置检查：

```bash
cd /mnt/workspace/Diffusion-Planner
./check_training_config.sh
```

## 📝 配置文件位置

- **训练脚本**: `/mnt/workspace/Diffusion-Planner/torch_run.sh`
- **训练代码**: `/mnt/workspace/Diffusion-Planner/train_predictor.py`
- **数据列表**: `/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json`

---

**配置完成时间**: $(date)
**状态**: ✅ 就绪，等待开始训练

