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
###################################

# 分布式训练配置
# --nproc-per-node: 每个节点的进程数，应该等于 GPU 数量
# 当前系统有 2 个 GPU，所以设置为 2
sudo -E $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--num_workers 2 \
--no-pin-mem \
--train_epochs 1000000 \

