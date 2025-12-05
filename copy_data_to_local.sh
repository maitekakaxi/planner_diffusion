#!/bin/bash
# 将OSS数据复制到本地的脚本

set -e  # 遇到错误立即退出

echo "=========================================="
echo "数据复制到本地脚本"
echo "=========================================="
echo ""

# 配置
OSS_DATA_DIR="/mnt/data/nuplan_dataset"
LOCAL_DATA_DIR="/mnt/workspace/Diffusion-Planner/data_local"
JSON_FILE="/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json"

# 检查源目录
if [ ! -d "$OSS_DATA_DIR" ]; then
    echo "❌ 错误: OSS数据目录不存在: $OSS_DATA_DIR"
    exit 1
fi

# 创建本地目录
echo "创建本地数据目录..."
mkdir -p "$LOCAL_DATA_DIR"
echo "✓ 本地目录: $LOCAL_DATA_DIR"
echo ""

# 检查空间
echo "检查可用空间..."
AVAILABLE=$(df -BG "$LOCAL_DATA_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
echo "  可用空间: ${AVAILABLE}GB"
echo "  需要空间: ~146GB"
echo ""

if [ "$AVAILABLE" -lt 200 ]; then
    echo "⚠️  警告: 可用空间可能不足，建议至少200GB"
    read -p "是否继续? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "=========================================="
echo "开始复制数据"
echo "=========================================="
echo ""
echo "⚠️  重要提示:"
echo "  1. 数据大小: ~146GB"
echo "  2. 预计时间: 10-30分钟（取决于网络速度）"
echo "  3. 可以使用 Ctrl+C 中断，已复制的文件会保留"
echo "  4. 建议在后台运行: nohup ./copy_data_to_local.sh > copy.log 2>&1 &"
echo ""
read -p "是否继续? (y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    exit 0
fi

echo ""
echo "开始复制..."
echo "时间: $(date)"
echo ""

# 使用rsync进行复制（支持断点续传）
# -a: 归档模式（保留权限、时间戳等）
# -v: 详细输出
# -h: 人类可读的大小
# --progress: 显示进度
# --partial: 保留部分传输的文件
# --partial-dir: 部分文件临时目录

rsync -avh --progress --partial --partial-dir=.rsync-partial \
    "$OSS_DATA_DIR"/*.npz \
    "$LOCAL_DATA_DIR/" 2>&1 | tee copy_progress.log

echo ""
echo "=========================================="
echo "复制完成"
echo "=========================================="
echo "时间: $(date)"
echo ""

# 验证文件数量
echo "验证复制的文件..."
LOCAL_COUNT=$(find "$LOCAL_DATA_DIR" -name "*.npz" -type f 2>/dev/null | wc -l)
echo "  本地文件数: $LOCAL_COUNT"

# 检查JSON文件中的文件数
if [ -f "$JSON_FILE" ]; then
    JSON_COUNT=$(python3 -c "import json; f=open('$JSON_FILE'); data=json.load(f); print(len(data))" 2>/dev/null)
    echo "  JSON文件数: $JSON_COUNT"
    
    if [ "$LOCAL_COUNT" -eq "$JSON_COUNT" ]; then
        echo "  ✓ 文件数量匹配！"
    else
        echo "  ⚠️  文件数量不匹配（可能部分文件未复制）"
    fi
fi

echo ""
echo "=========================================="
echo "下一步操作"
echo "=========================================="
echo ""
echo "1. 更新训练脚本中的路径:"
echo "   将 TRAIN_SET_PATH 改为: $LOCAL_DATA_DIR"
echo ""
echo "2. 重新启动训练:"
echo "   cd /mnt/workspace/Diffusion-Planner"
echo "   ./torch_run.sh"
echo ""

