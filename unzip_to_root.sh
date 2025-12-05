#!/bin/bash
# 将zip文件解压到根目录（有足够空间）

set -e

ZIP_FILE="$1"
TARGET_DIR="/data/diffusion_planner_cache"

if [ -z "$ZIP_FILE" ]; then
    echo "用法: $0 <zip文件路径>"
    echo "示例: $0 /mnt/workspace/dataset/diffusion_planner_cache2.zip"
    exit 1
fi

if [ ! -f "$ZIP_FILE" ]; then
    echo "❌ 错误: 文件不存在: $ZIP_FILE"
    exit 1
fi

echo "=========================================="
echo "解压到根目录（有足够空间）"
echo "=========================================="
echo ""
echo "源文件: $ZIP_FILE"
echo "目标目录: $TARGET_DIR"
echo ""

# 创建目标目录
mkdir -p "$TARGET_DIR"

# 检查空间
AVAILABLE=$(df -BG "$TARGET_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
ZIP_SIZE=$(du -BG "$ZIP_FILE" | cut -f1 | sed 's/G//')
echo "可用空间: ${AVAILABLE}GB"
echo "ZIP大小: ${ZIP_SIZE}GB"
echo ""

if [ "$AVAILABLE" -lt "$((ZIP_SIZE * 2))" ]; then
    echo "⚠️  警告: 可用空间可能不足"
    read -p "是否继续? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "开始解压..."
echo "时间: $(date)"
echo ""

# 解压到目标目录
unzip -q "$ZIP_FILE" -d "$TARGET_DIR"

echo ""
echo "=========================================="
echo "解压完成"
echo "=========================================="
echo "时间: $(date)"
echo ""
echo "文件位置: $TARGET_DIR"
echo ""

# 统计文件数
NPZ_COUNT=$(find "$TARGET_DIR" -name "*.npz" -type f 2>/dev/null | wc -l)
echo "解压的 .npz 文件数: $NPZ_COUNT"
echo ""

