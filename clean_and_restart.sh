#!/bin/bash
# 清理磁盘并重新启动训练

echo "=========================================="
echo "清理磁盘空间并重新启动训练"
echo "=========================================="
echo ""

cd /mnt/workspace/Diffusion-Planner

# 1. 停止当前训练（如果正在运行）
echo "1. 停止当前训练进程..."
pkill -f "train_predictor.py" 2>/dev/null
sleep 2
echo "✓ 训练进程已停止"
echo ""

# 2. 清理旧的日志文件
echo "2. 清理旧的日志文件..."
find training_log -name "training_*.log" -type f -delete 2>/dev/null
find training_log -name "training_*.pid" -type f -delete 2>/dev/null
echo "✓ 已清理日志文件"
echo ""

# 3. 清理wandb数据（占用大量空间）
echo "3. 清理wandb数据..."
find training_log -type d -name "wandb" -exec rm -rf {} + 2>/dev/null
find training_log -type d -name "offline-run-*" -exec rm -rf {} + 2>/dev/null
echo "✓ 已清理wandb数据"
echo ""

# 4. 清理TensorBoard日志
echo "4. 清理TensorBoard日志..."
find training_log -type d -name "tb" -exec rm -rf {} + 2>/dev/null
echo "✓ 已清理TensorBoard日志"
echo ""

# 5. 清理旧的模型检查点（保留最新的3个）
echo "5. 清理旧的模型检查点..."
MODEL_COUNT=$(find training_log -name "model_epoch_*.pth" -type f 2>/dev/null | wc -l)
if [ "$MODEL_COUNT" -gt 3 ]; then
    find training_log -name "model_epoch_*.pth" -type f | sort -V | head -n -3 | xargs rm -f 2>/dev/null
    echo "✓ 已清理旧的模型检查点（保留最新3个）"
else
    echo "✓ 模型检查点数量较少，无需清理"
fi
echo ""

# 6. 清理评估结果文件
echo "6. 清理评估结果文件..."
find training_log -name "evaluation_results_*.json" -type f -mtime +7 -delete 2>/dev/null
echo "✓ 已清理旧的评估结果"
echo ""

echo "=========================================="
echo "清理完成！"
echo "=========================================="
echo ""

# 7. 重新启动训练
echo "7. 重新启动训练（不写入磁盘）..."
bash torch_run_background.sh

echo ""
echo "训练已在后台启动，所有输出已重定向到 /dev/null"
echo "不会写入任何日志文件或wandb数据"

