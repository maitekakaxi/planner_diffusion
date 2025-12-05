#!/bin/bash
# 检查 JSON 文件生成进度

OUTPUT_FILE="/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json"
LOG_FILE="generate_json.log"

echo "=========================================="
echo "检查 JSON 文件生成进度"
echo "=========================================="
echo ""

# 检查输出文件是否存在
if [ -f "$OUTPUT_FILE" ]; then
    echo "✓ JSON 文件已生成: $OUTPUT_FILE"
    
    # 检查文件大小
    FILE_SIZE=$(stat -f%z "$OUTPUT_FILE" 2>/dev/null || stat -c%s "$OUTPUT_FILE" 2>/dev/null)
    echo "  文件大小: $(numfmt --to=iec-i --suffix=B $FILE_SIZE 2>/dev/null || echo "${FILE_SIZE} bytes")"
    
    # 统计文件数量（如果文件已生成）
    if command -v python3 &> /dev/null; then
        FILE_COUNT=$(python3 -c "import json; f=open('$OUTPUT_FILE'); data=json.load(f); print(len(data))" 2>/dev/null)
        if [ ! -z "$FILE_COUNT" ]; then
            echo "  包含文件数: $FILE_COUNT"
        fi
    fi
    echo ""
    echo "✅ 生成完成！"
else
    echo "⏳ JSON 文件尚未生成"
    echo ""
    
    # 检查是否有日志文件
    if [ -f "$LOG_FILE" ]; then
        echo "查看最近的日志："
        tail -20 "$LOG_FILE"
    else
        echo "提示：脚本可能仍在运行中..."
        echo "     由于数据在 OSS 上，可能需要 10-30 分钟"
    fi
fi

echo ""
echo "=========================================="

