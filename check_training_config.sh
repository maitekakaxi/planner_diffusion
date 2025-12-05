#!/bin/bash
# 检查训练配置是否正确

echo "=========================================="
echo "训练配置检查"
echo "=========================================="
echo ""

# 1. 检查 Python 环境
echo "1. 检查 Python 环境..."
PYTHON_PATH="/root/miniconda3/envs/diffusion_planner/bin/python"
if [ -f "$PYTHON_PATH" ]; then
    echo "   ✓ Python 路径存在: $PYTHON_PATH"
    PYTHON_VERSION=$($PYTHON_PATH --version 2>&1)
    echo "   - 版本: $PYTHON_VERSION"
else
    echo "   ✗ Python 路径不存在: $PYTHON_PATH"
fi
echo ""

# 2. 检查依赖
echo "2. 检查关键依赖..."
if [ -f "$PYTHON_PATH" ]; then
    $PYTHON_PATH -c "import torch; print(f'   ✓ torch {torch.__version__}')" 2>/dev/null || echo "   ✗ torch 未安装"
    $PYTHON_PATH -c "import torch; print(f'   ✓ CUDA 可用: {torch.cuda.is_available()}')" 2>/dev/null || echo "   ✗ CUDA 检查失败"
    $PYTHON_PATH -c "import torch; print(f'   ✓ GPU 数量: {torch.cuda.device_count()}')" 2>/dev/null || echo "   ✗ GPU 检查失败"
fi
echo ""

# 3. 检查数据路径
echo "3. 检查数据路径..."
TRAIN_SET_PATH="/mnt/data/nuplan_dataset"
TRAIN_SET_LIST_PATH="/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json"

if [ -d "$TRAIN_SET_PATH" ]; then
    echo "   ✓ 数据目录存在: $TRAIN_SET_PATH"
    # 不遍历，只检查目录可访问
    NPZ_COUNT=$(find "$TRAIN_SET_PATH" -maxdepth 1 -name "*.npz" 2>/dev/null | wc -l)
    if [ "$NPZ_COUNT" -gt 0 ]; then
        echo "   - 找到 .npz 文件（至少 $NPZ_COUNT 个，可能更多）"
    else
        echo "   ⚠️  未在顶层目录找到 .npz 文件（可能在子目录中）"
    fi
else
    echo "   ✗ 数据目录不存在: $TRAIN_SET_PATH"
fi

if [ -f "$TRAIN_SET_LIST_PATH" ]; then
    echo "   ✓ JSON 列表文件存在: $TRAIN_SET_LIST_PATH"
    FILE_SIZE=$(stat -f%z "$TRAIN_SET_LIST_PATH" 2>/dev/null || stat -c%s "$TRAIN_SET_LIST_PATH" 2>/dev/null)
    FILE_SIZE_MB=$(echo "scale=2; $FILE_SIZE / 1024 / 1024" | bc 2>/dev/null || echo "$(($FILE_SIZE / 1024 / 1024))")
    echo "   - 文件大小: ${FILE_SIZE_MB} MB"
    
    # 检查 JSON 文件中的文件数量
    if command -v python3 &> /dev/null; then
        FILE_COUNT=$(python3 -c "import json; f=open('$TRAIN_SET_LIST_PATH'); data=json.load(f); print(len(data))" 2>/dev/null)
        if [ ! -z "$FILE_COUNT" ]; then
            echo "   - 包含文件数: $FILE_COUNT"
        fi
    fi
else
    echo "   ✗ JSON 列表文件不存在: $TRAIN_SET_LIST_PATH"
fi
echo ""

# 4. 检查 GPU
echo "4. 检查 GPU..."
GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
if [ "$GPU_COUNT" -gt 0 ]; then
    echo "   ✓ 检测到 $GPU_COUNT 个 GPU"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null | head -2 | sed 's/^/   - /'
    
    # 检查 CUDA_VISIBLE_DEVICES 配置
    EXPECTED_GPUS=2
    if [ "$GPU_COUNT" -ge "$EXPECTED_GPUS" ]; then
        echo "   ✓ GPU 数量满足要求（需要 $EXPECTED_GPUS 个，有 $GPU_COUNT 个）"
    else
        echo "   ⚠️  GPU 数量不足（需要 $EXPECTED_GPUS 个，只有 $GPU_COUNT 个）"
        echo "      请修改 torch_run.sh 中的 CUDA_VISIBLE_DEVICES 和 --nproc-per-node"
    fi
else
    echo "   ✗ 未检测到 GPU"
fi
echo ""

# 5. 检查训练脚本
echo "5. 检查训练脚本配置..."
TRAIN_SCRIPT="/mnt/workspace/Diffusion-Planner/torch_run.sh"
if [ -f "$TRAIN_SCRIPT" ]; then
    echo "   ✓ 训练脚本存在: $TRAIN_SCRIPT"
    
    # 检查是否还有未配置的占位符
    if grep -q "REPLACE_WITH" "$TRAIN_SCRIPT"; then
        echo "   ✗ 脚本中还有未配置的占位符（REPLACE_WITH）"
        grep "REPLACE_WITH" "$TRAIN_SCRIPT" | sed 's/^/     /'
    else
        echo "   ✓ 脚本配置完整（无占位符）"
    fi
else
    echo "   ✗ 训练脚本不存在: $TRAIN_SCRIPT"
fi
echo ""

# 6. 检查工作目录
echo "6. 检查工作目录..."
WORK_DIR="/mnt/workspace/Diffusion-Planner"
if [ -d "$WORK_DIR" ]; then
    echo "   ✓ 工作目录存在: $WORK_DIR"
    if [ -f "$WORK_DIR/train_predictor.py" ]; then
        echo "   ✓ 训练脚本 train_predictor.py 存在"
    else
        echo "   ✗ 训练脚本 train_predictor.py 不存在"
    fi
else
    echo "   ✗ 工作目录不存在: $WORK_DIR"
fi
echo ""

echo "=========================================="
echo "配置检查完成"
echo "=========================================="
echo ""
echo "如果所有检查都通过，可以开始训练："
echo "  cd /mnt/workspace/Diffusion-Planner"
echo "  chmod +x torch_run.sh"
echo "  ./torch_run.sh"
echo ""

