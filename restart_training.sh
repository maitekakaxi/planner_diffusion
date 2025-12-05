#!/bin/bash
# 重启训练脚本（不保存权重）

echo "=========================================="
echo "重启训练（不保存权重）"
echo "=========================================="
echo ""

cd /mnt/workspace/Diffusion-Planner

# 1. 停止当前训练进程
echo "1. 停止当前训练进程..."
pkill -f "train_predictor.py" 2>/dev/null
sleep 3
echo "✓ 训练进程已停止"
echo ""

# 2. 检查GPU状态
echo "2. 检查GPU状态..."
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | \
    awk -F', ' '{printf "GPU %s: %s MiB, 利用率: %s%%\n", $1, $2, $3}' || echo "无法获取GPU状态"
echo ""

# 3. 重新启动训练
echo "3. 启动训练..."
echo "   配置："
echo "   - Epochs: 1000000"
echo "   - 保存频率: 每 2000000 个 epoch（不会保存）"
echo "   - 日志: 输出到 /dev/null（不写入磁盘）"
echo "   - wandb: 已禁用"
echo ""

bash torch_run_background.sh

echo ""
echo "=========================================="
echo "训练已重新启动！"
echo "=========================================="
echo ""
echo "验证训练是否启动："
sleep 2
ps aux | grep train_predictor | grep -v grep | head -2 || echo "未找到训练进程，请检查日志"

