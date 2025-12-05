# 启动训练任务

由于终端命令执行有问题，请手动在终端执行以下命令来启动训练：

## 方法1：使用后台训练脚本（推荐）

```bash
cd /mnt/workspace/Diffusion-Planner

# 停止旧进程（如果有）
pkill -f train_predictor.py
sleep 2

# 启动训练
bash torch_run_background.sh
```

## 方法2：直接执行命令

```bash
cd /mnt/workspace/Diffusion-Planner

# 停止旧进程
pkill -f train_predictor.py
sleep 2

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1
export WANDB_MODE=disabled
export WANDB_DISABLED=true

# 启动训练
nohup sudo -E env WANDB_MODE=disabled WANDB_DISABLED=true \
    /root/miniconda3/envs/diffusion_planner/bin/python -m torch.distributed.run \
    --nnodes 1 \
    --nproc-per-node 2 \
    --standalone \
    train_predictor.py \
    --train_set /mnt/workspace/dataset/diffusion_planner_cache0/ \
    --train_set_list /mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json \
    --num_workers 2 \
    --no-pin-mem \
    --train_epochs 1000000 \
    --use_wandb False \
    --save_utd 2000000 \
    > /dev/null 2>&1 &
```

## 验证训练是否启动

```bash
# 查看训练进程
ps aux | grep train_predictor | grep -v grep

# 查看GPU使用情况
nvidia-smi
```

## 训练配置

- **Epochs**: 1000000
- **保存频率**: 每 2000000 个 epoch（不会保存，因为 2000000 > 1000000）
- **日志**: 输出到 /dev/null（不写入磁盘）
- **wandb**: 已禁用
- **不会保存任何权重文件**

## 停止训练

```bash
pkill -f train_predictor.py
```

