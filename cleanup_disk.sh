#!/bin/bash
# 清理磁盘空间脚本

echo "=========================================="
echo "开始清理磁盘空间"
echo "=========================================="

cd /mnt/workspace/Diffusion-Planner

# 1. 删除旧的训练日志文件（保留最新的）
echo "清理旧的训练日志文件..."
find training_log -name "training_*.log" -type f -mtime +1 -delete 2>/dev/null
echo "✓ 已清理旧的日志文件"

# 2. 删除旧的PID文件
echo "清理旧的PID文件..."
find training_log -name "training_*.pid" -type f -mtime +1 -delete 2>/dev/null
echo "✓ 已清理旧的PID文件"

# 3. 删除wandb离线运行数据（占用大量空间）
echo "清理wandb离线数据..."
find training_log -type d -name "wandb" -exec rm -rf {} + 2>/dev/null
find training_log -type d -name "offline-run-*" -exec rm -rf {} + 2>/dev/null
echo "✓ 已清理wandb数据"

# 4. 删除TensorBoard日志（可选，如果需要可以保留）
echo "清理TensorBoard日志..."
find training_log -type d -name "tb" -exec rm -rf {} + 2>/dev/null
echo "✓ 已清理TensorBoard日志"

# 5. 删除旧的模型检查点（保留最新的几个）
echo "清理旧的模型检查点..."
find training_log -name "model_epoch_*.pth" -type f | sort -V | head -n -5 | xargs rm -f 2>/dev/null
echo "✓ 已清理旧的模型检查点（保留最新5个）"

# 6. 删除评估结果文件（保留最新的）
echo "清理旧的评估结果..."
find training_log -name "evaluation_results_*.json" -type f -mtime +7 -delete 2>/dev/null
echo "✓ 已清理旧的评估结果"

echo ""
echo "=========================================="
echo "清理完成！"
echo "=========================================="

