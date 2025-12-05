#!/bin/bash
# 清理训练日志文件，释放磁盘空间

echo "=========================================="
echo "开始清理训练日志文件"
echo "=========================================="
echo ""

cd /mnt/workspace/Diffusion-Planner/training_log

# 1. 删除训练日志文件
echo "1. 删除训练日志文件 (*.log)..."
rm -f training_*.log 2>/dev/null
echo "✓ 已删除日志文件"
echo ""

# 2. 删除PID文件
echo "2. 删除PID文件 (*.pid)..."
rm -f training_*.pid 2>/dev/null
echo "✓ 已删除PID文件"
echo ""

# 3. 删除wandb目录
echo "3. 删除wandb数据目录..."
find . -type d -name "wandb" -exec rm -rf {} + 2>/dev/null
echo "✓ 已删除wandb目录"
echo ""

# 4. 删除TensorBoard日志目录
echo "4. 删除TensorBoard日志目录..."
find . -type d -name "tb" -exec rm -rf {} + 2>/dev/null
echo "✓ 已删除TensorBoard目录"
echo ""

# 5. 删除offline-run目录
echo "5. 删除wandb offline-run目录..."
find . -type d -name "offline-run-*" -exec rm -rf {} + 2>/dev/null
echo "✓ 已删除offline-run目录"
echo ""

# 6. 删除旧的评估结果文件
echo "6. 删除旧的评估结果文件..."
find . -name "evaluation_results_*.json" -type f -delete 2>/dev/null
echo "✓ 已删除评估结果文件"
echo ""

echo "=========================================="
echo "清理完成！"
echo "=========================================="
echo ""
echo "检查磁盘空间："
df -h /mnt/workspace | tail -1

