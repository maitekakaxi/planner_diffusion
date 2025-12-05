#!/bin/bash
# 检查训练任务状态的脚本

LOG_DIR="/mnt/workspace/Diffusion-Planner/training_log"
LATEST_LOG=$(ls -t ${LOG_DIR}/training_*.log 2>/dev/null | head -1)
LATEST_PID=$(ls -t ${LOG_DIR}/training_*.pid 2>/dev/null | head -1)

if [ -z "$LATEST_LOG" ]; then
    echo "❌ 未找到训练日志文件"
    exit 1
fi

echo "=========================================="
echo "训练任务状态"
echo "=========================================="
echo ""

# 检查进程
if [ -f "$LATEST_PID" ]; then
    PID=$(cat $LATEST_PID)
    if ps -p $PID > /dev/null 2>&1; then
        echo "✅ 训练进程正在运行 (PID: $PID)"
    else
        echo "❌ 训练进程已停止 (PID: $PID)"
    fi
else
    echo "⚠️  未找到 PID 文件"
fi

echo ""
echo "=========================================="
echo "GPU 使用情况"
echo "=========================================="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | \
    awk -F', ' '{printf "GPU %s (%s): %s/%s MiB (%.1f%%), 利用率: %s%%\n", $1, $2, $3, $4, ($3/$4)*100, $5}'

echo ""
echo "=========================================="
echo "最新日志 (最后 20 行)"
echo "=========================================="
echo "日志文件: $LATEST_LOG"
echo ""
tail -20 "$LATEST_LOG"

echo ""
echo "=========================================="
echo "常用命令"
echo "=========================================="
echo "查看完整日志: tail -f $LATEST_LOG"
echo "查看进程: ps aux | grep train_predictor | grep -v grep"
if [ -f "$LATEST_PID" ]; then
    echo "停止训练: kill \$(cat $LATEST_PID)"
fi

