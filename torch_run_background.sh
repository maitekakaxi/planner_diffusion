#!/bin/bash
# GPU Configuration - 根据实际GPU数量调整
export CUDA_VISIBLE_DEVICES=0,1

###################################
# User Configuration Section
###################################
# Python 路径 - 使用 conda 环境
RUN_PYTHON_PATH="/root/miniconda3/envs/diffusion_planner/bin/python"

# 训练数据路径 - 使用本地解压的数据（速度快）
TRAIN_SET_PATH="/mnt/workspace/dataset/diffusion_planner_cache0/"  # npz 文件所在目录（本地存储，速度快）
TRAIN_SET_LIST_PATH="/mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json"  # 数据列表文件（本地生成的JSON，已验证与官方相同）

# 日志文件路径
LOG_DIR="/mnt/workspace/Diffusion-Planner/training_log"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}.log"
PID_FILE="${LOG_DIR}/training_${TIMESTAMP}.pid"

# 创建日志目录
mkdir -p ${LOG_DIR}

###################################
# 后台运行训练任务
###################################
echo "=========================================="
echo "开始后台训练任务"
echo "=========================================="
echo "训练日志: ${LOG_FILE}"
echo "进程ID文件: ${PID_FILE}"
echo "=========================================="
echo ""

# 使用 nohup 在后台运行，输出重定向到 /dev/null（不写入磁盘）
cd /mnt/workspace/Diffusion-Planner

# 设置环境变量禁用wandb和tensorboard写入
export WANDB_MODE=disabled
export WANDB_DISABLED=true

nohup sudo -E env WANDB_MODE=disabled WANDB_DISABLED=true ${RUN_PYTHON_PATH} -m torch.distributed.run \
    --nnodes 1 \
    --nproc-per-node 2 \
    --standalone \
    train_predictor.py \
    --train_set ${TRAIN_SET_PATH} \
    --train_set_list ${TRAIN_SET_LIST_PATH} \
    --num_workers 2 \
    --no-pin-mem \
    --train_epochs 1000000 \
    --use_wandb False \
    --save_utd 2000000 \
    > /dev/null 2>&1 &

# 获取进程ID
TRAIN_PID=$!
echo $TRAIN_PID > ${PID_FILE}

echo "训练任务已在后台启动！"
echo "进程ID: ${TRAIN_PID}"
echo "日志文件: ${LOG_FILE}"
echo "PID文件: ${PID_FILE}"
echo ""
echo "查看日志: tail -f ${LOG_FILE}"
echo "查看进程: ps aux | grep train_predictor"
echo "停止训练: kill \$(cat ${PID_FILE})"
echo ""

