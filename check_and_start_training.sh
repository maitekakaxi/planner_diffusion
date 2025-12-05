#!/bin/bash
# 检查训练状态，如果没有运行则启动训练

echo "=========================================="
echo "检查训练状态"
echo "=========================================="
echo ""

# 检查是否有训练进程
TRAIN_PROCESSES=$(ps aux | grep train_predictor | grep -v grep)

if [ -z "$TRAIN_PROCESSES" ]; then
    echo "❌ 没有发现训练进程在运行"
    echo ""
    echo "正在启动训练..."
    echo ""
    
    cd /mnt/workspace/Diffusion-Planner
    
    # 停止可能残留的进程
    pkill -f train_predictor.py 2>/dev/null
    sleep 2
    
    # 启动训练
    bash torch_run_background.sh
    
    echo ""
    echo "等待3秒后检查训练进程..."
    sleep 3
    
    # 再次检查
    TRAIN_PROCESSES=$(ps aux | grep train_predictor | grep -v grep)
    if [ -z "$TRAIN_PROCESSES" ]; then
        echo "❌ 训练启动失败，请检查错误信息"
    else
        echo "✅ 训练已成功启动！"
        echo ""
        echo "训练进程："
        echo "$TRAIN_PROCESSES" | head -3
    fi
else
    echo "✅ 训练进程正在运行："
    echo ""
    echo "$TRAIN_PROCESSES" | head -5
    echo ""
    echo "进程数量: $(echo "$TRAIN_PROCESSES" | wc -l)"
fi

echo ""
echo "=========================================="
echo "GPU 使用情况"
echo "=========================================="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | \
    awk -F', ' '{printf "GPU %s: %s/%s MiB (%.1f%%), 利用率: %s%%\n", $1, $2, $3, ($2/$3)*100, $4}' 2>/dev/null || echo "无法获取GPU信息"

echo ""
echo "=========================================="

