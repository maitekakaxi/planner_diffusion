#!/bin/bash
# 闭环仿真测试脚本
# 使用训练好的模型进行仿真，不影响训练过程

export CUDA_VISIBLE_DEVICES=0,1  # 只使用前两个GPU，避免与训练冲突
export HYDRA_FULL_ERROR=1

###################################
# 配置区域
###################################
# nuPlan 环境变量
export NUPLAN_DEVKIT_ROOT="/mnt/workspace/nuplan-devkit"
export NUPLAN_DATA_ROOT="/mnt/data"  # 根据实际情况调整
export NUPLAN_MAPS_ROOT="/mnt/data/nuplan-v1.1/maps"  # 根据实际情况调整
export NUPLAN_EXP_ROOT="/mnt/data/nuplan-v1.1/exp"  # 根据实际情况调整

# 数据集分割（使用较小的测试集）
SPLIT="val14"  # 或 "test14-random", "test14-hard"

# 挑战类型
CHALLENGE="closed_loop_nonreactive_agents"  # 非反应式（其他车辆不响应ego）

# 模型检查点（使用训练好的模型）
TRAIN_LOG_DIR="/mnt/workspace/Diffusion-Planner/training_log/diffusion-planner-training/2025-11-25-16:24:16"
ARGS_FILE="${TRAIN_LOG_DIR}/args.json"
CKPT_FILE="${TRAIN_LOG_DIR}/latest.pth"  # 使用最新模型

# 实验标识
BRANCH_NAME="diffusion_planner_test"
TIMESTAMP=$(date "+%Y-%m-%d-%H-%M-%S")
EXPERIMENT_UID="diffusion_planner/${SPLIT}/${BRANCH_NAME}/epoch120_${TIMESTAMP}"
###################################

# 检查文件是否存在
if [ ! -f "$ARGS_FILE" ]; then
    echo "错误: args.json 不存在: $ARGS_FILE"
    exit 1
fi

if [ ! -f "$CKPT_FILE" ]; then
    echo "错误: 检查点文件不存在: $CKPT_FILE"
    exit 1
fi

if [ ! -d "$NUPLAN_DEVKIT_ROOT" ]; then
    echo "错误: nuplan-devkit 目录不存在: $NUPLAN_DEVKIT_ROOT"
    exit 1
fi

echo "=========================================="
echo "闭环仿真测试配置"
echo "=========================================="
echo "检查点: $CKPT_FILE"
echo "参数文件: $ARGS_FILE"
echo "数据集: $SPLIT"
echo "挑战类型: $CHALLENGE"
echo "实验ID: $EXPERIMENT_UID"
echo "=========================================="
echo ""

# 设置场景构建器
if [ "$SPLIT" == "val14" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi

PLANNER="diffusion_planner"

# 运行仿真
echo "开始运行闭环仿真..."
echo "注意: 这将使用 GPU 0,1，不会影响训练（训练使用 GPU 0,1）"
echo ""

cd /mnt/workspace/Diffusion-Planner

python $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py \
    +simulation=$CHALLENGE \
    planner=$PLANNER \
    planner.diffusion_planner.config.args_file=$ARGS_FILE \
    planner.diffusion_planner.ckpt_path=$CKPT_FILE \
    scenario_builder=$SCENARIO_BUILDER \
    scenario_filter=$SPLIT \
    experiment_uid=$EXPERIMENT_UID \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=32 \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation=0.5 \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[pkg://diffusion_planner.config.scenario_filter, pkg://diffusion_planner.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"

echo ""
echo "仿真完成！结果保存在 nuPlan 的输出目录中"

