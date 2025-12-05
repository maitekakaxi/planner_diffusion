#!/bin/bash
# 生成输入-输出配对数据（用于强化学习）
# 输出直接保存到 workspace 目录

cd /mnt/workspace/Diffusion-Planner

python generate_input_output_pairs.py \
    --checkpoint training_log/diffusion-planner-training/2025-11-25-16:24:16/model_epoch_500_trainloss_0.0486.pth \
    --args_file training_log/diffusion-planner-training/2025-11-25-16:24:16/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list diffusion_planner_training_local.json \
    --output_dir /mnt/workspace/data_rf \
    --batch_size 32 \
    --num_samples 10 \
    --seed 42 \
    --use_ema

echo "数据生成完成！输出目录: /mnt/workspace"

