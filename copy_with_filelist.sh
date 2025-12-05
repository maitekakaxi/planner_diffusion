#!/bin/bash
# 使用文件列表方式复制数据（更可靠）

set -e

SOURCE_DIR="/mnt/data/nuplan_dataset"
TARGET_DIR="/mnt/local_training_data"
JSON_FILE="/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json"
LOG_FILE="/mnt/workspace/Diffusion-Planner/copy_progress.log"

echo "=========================================="
echo "使用文件列表方式复制数据"
echo "=========================================="
echo ""

# 检查JSON文件
if [ ! -f "$JSON_FILE" ]; then
    echo "❌ 错误: JSON文件不存在: $JSON_FILE"
    exit 1
fi

# 创建目标目录
mkdir -p "$TARGET_DIR"

# 获取文件总数
TOTAL=$(python3 -c "import json; f=open('$JSON_FILE'); data=json.load(f); print(len(data))" 2>/dev/null)
echo "总文件数: $TOTAL"
echo "目标目录: $TARGET_DIR"
echo "日志文件: $LOG_FILE"
echo ""

# 使用Python脚本复制（更可靠）
python3 << EOF
import json
import os
import shutil
import time
from pathlib import Path

source_dir = "$SOURCE_DIR"
target_dir = "$TARGET_DIR"
json_file = "$JSON_FILE"
log_file = "$LOG_FILE"

# 读取文件列表
with open(json_file, 'r') as f:
    file_list = json.load(f)

total = len(file_list)
copied = 0
failed = 0
start_time = time.time()

print(f"开始复制 {total:,} 个文件...")
print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print()

# 创建目标目录
os.makedirs(target_dir, exist_ok=True)

# 打开日志文件
with open(log_file, 'w') as log:
    log.write(f"开始复制 {total:,} 个文件\\n")
    log.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\\n\\n")
    
    for i, filename in enumerate(file_list, 1):
        source_path = os.path.join(source_dir, filename)
        target_path = os.path.join(target_dir, filename)
        
        # 如果文件已存在，跳过
        if os.path.exists(target_path):
            continue
        
        try:
            # 复制文件
            shutil.copy2(source_path, target_path)
            copied += 1
            
            # 每1000个文件输出一次进度
            if i % 1000 == 0 or i == total:
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (total - i) / rate if rate > 0 else 0
                
                progress = (i / total) * 100
                msg = f"进度: {i:,}/{total:,} ({progress:.1f}%) | 已复制: {copied:,} | 失败: {failed} | 预计剩余: {remaining/60:.1f}分钟"
                print(msg)
                log.write(msg + "\\n")
                log.flush()
                
        except Exception as e:
            failed += 1
            error_msg = f"错误复制 {filename}: {e}"
            print(error_msg)
            log.write(error_msg + "\\n")
            log.flush()

elapsed_total = time.time() - start_time
print()
print(f"复制完成!")
print(f"  总文件: {total:,}")
print(f"  成功: {copied:,}")
print(f"  失败: {failed}")
print(f"  总耗时: {elapsed_total/60:.1f} 分钟")
print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
EOF

echo ""
echo "=========================================="
echo "复制完成！"
echo "=========================================="

