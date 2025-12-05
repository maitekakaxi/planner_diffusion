#!/bin/bash
# 解压所有zip文件到 /mnt/dataset_processed 目录

set -e

TARGET_DIR="/mnt/dataset_processed"
LOG_FILE="/mnt/workspace/Diffusion-Planner/unzip_progress.log"

echo "=========================================="
echo "解压所有数据集zip文件"
echo "=========================================="
echo ""
echo "目标目录: $TARGET_DIR"
echo "日志文件: $LOG_FILE"
echo ""

cd "$TARGET_DIR"

# 获取所有zip文件并按数字顺序排序
ZIP_FILES=($(ls -1 diffusion_planner_cache*.zip 2>/dev/null | sort -V))

if [ ${#ZIP_FILES[@]} -eq 0 ]; then
    echo "❌ 错误: 未找到zip文件"
    exit 1
fi

echo "找到 ${#ZIP_FILES[@]} 个zip文件"
echo ""

# 检查空间
TOTAL_SIZE=$(du -cb diffusion_planner_cache*.zip 2>/dev/null | tail -1 | awk '{print $1}')
TOTAL_SIZE_GB=$(python3 -c "print(f'{int($TOTAL_SIZE) / 1024 / 1024 / 1024:.2f}')")
echo "压缩文件总大小: ${TOTAL_SIZE_GB} GB"
echo "解压后预计: ~146 GB"
echo ""

AVAILABLE=$(df -BG "$TARGET_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
echo "可用空间: ${AVAILABLE}GB"
echo ""

if [ "$AVAILABLE" -lt 200 ]; then
    echo "⚠️  警告: 可用空间可能不足"
    # 非交互模式自动继续
    echo "自动继续..."
fi

echo ""
echo "开始解压..."
echo "时间: $(date)"
echo ""

# 记录开始时间
START_TIME=$(date +%s)

# 解压每个zip文件
for i in "${!ZIP_FILES[@]}"; do
    ZIP_FILE="${ZIP_FILES[$i]}"
    FILE_NUM=$((i + 1))
    
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "[$FILE_NUM/${#ZIP_FILES[@]}] 解压: $ZIP_FILE" | tee -a "$LOG_FILE"
    echo "时间: $(date)" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    
    # 解压到当前目录（TARGET_DIR）
    unzip -q -o "$ZIP_FILE" -d "$TARGET_DIR" 2>&1 | tee -a "$LOG_FILE"
    
    # 检查解压的文件数
    NPZ_COUNT=$(find "$TARGET_DIR" -name "*.npz" -type f 2>/dev/null | wc -l)
    
    ELAPSED=$(($(date +%s) - START_TIME))
    ELAPSED_MIN=$(python3 -c "print(f'{int($ELAPSED) / 60:.1f}')")
    
    echo "✓ 完成: $ZIP_FILE" | tee -a "$LOG_FILE"
    echo "  当前总文件数: $NPZ_COUNT" | tee -a "$LOG_FILE"
    echo "  已用时间: ${ELAPSED_MIN} 分钟" | tee -a "$LOG_FILE"
    
    # 估算剩余时间
    if [ $FILE_NUM -gt 0 ]; then
        AVG_TIME_PER_FILE=$(python3 -c "print(f'{int($ELAPSED) / $FILE_NUM:.2f}')")
        REMAINING_FILES=$((${#ZIP_FILES[@]} - $FILE_NUM))
        ESTIMATED_REMAINING=$(python3 -c "print(f'{int($AVG_TIME_PER_FILE) * $REMAINING_FILES / 60:.1f}')")
        echo "  预计剩余时间: ${ESTIMATED_REMAINING} 分钟" | tee -a "$LOG_FILE"
    fi
done

# 最终统计
END_TIME=$(date +%s)
TOTAL_TIME=$(($END_TIME - $START_TIME))
TOTAL_TIME_MIN=$(python3 -c "print(f'{int($TOTAL_TIME) / 60:.1f}')")
TOTAL_TIME_HOUR=$(python3 -c "print(f'{int($TOTAL_TIME) / 3600:.2f}')")

FINAL_NPZ_COUNT=$(find "$TARGET_DIR" -name "*.npz" -type f 2>/dev/null | wc -l)
FINAL_SIZE=$(du -sh "$TARGET_DIR" 2>/dev/null | cut -f1)

echo "" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo "解压完成！" | tee -a "$LOG_FILE"
echo "==========================================" | tee -a "$LOG_FILE"
echo "总文件数: $FINAL_NPZ_COUNT" | tee -a "$LOG_FILE"
echo "总大小: $FINAL_SIZE" | tee -a "$LOG_FILE"
echo "总耗时: ${TOTAL_TIME_MIN} 分钟 (${TOTAL_TIME_HOUR} 小时)" | tee -a "$LOG_FILE"
echo "完成时间: $(date)" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "✓ 所有文件已解压到: $TARGET_DIR" | tee -a "$LOG_FILE"
echo "✓ 可以开始训练了！" | tee -a "$LOG_FILE"

