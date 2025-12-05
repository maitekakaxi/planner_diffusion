#!/bin/bash
# 快速清理脚本
cd /mnt/workspace/Diffusion-Planner
pkill -f train_predictor.py
find training_log -name "*.log" -delete
find training_log -name "wandb" -type d -exec rm -rf {} + 2>/dev/null
find training_log -name "tb" -type d -exec rm -rf {} + 2>/dev/null
echo "清理完成"

