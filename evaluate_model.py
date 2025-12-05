#!/usr/bin/env python3
"""
评估训练好的 Diffusion-Planner 模型
计算 ADE, FDE, Miss Rate 等指标
"""

import argparse
import json
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.dataset import DiffusionPlannerData
from diffusion_planner.utils.train_utils import resume_model
from diffusion_planner.utils.normalizer import StateNormalizer, ObservationNormalizer
from diffusion_planner.utils import ddp


def compute_metrics(predictions, targets, miss_threshold=2.0):
    """
    计算 ADE, FDE, Miss Rate 等指标
    
    Args:
        predictions: [B, T, 4] 预测轨迹 (x, y, cos, sin)
        targets: [B, T, 4] 真实轨迹 (x, y, cos, sin)
        miss_threshold: Miss Rate 的阈值（米）
    
    Returns:
        metrics: dict with ADE, FDE, Miss Rate
    """
    # 转换为 (x, y) 坐标
    pred_xy = predictions[..., :2]  # [B, T, 2]
    target_xy = targets[..., :2]   # [B, T, 2]
    
    # 计算每个时间步的 L2 距离
    distances = torch.norm(pred_xy - target_xy, dim=-1)  # [B, T]
    
    # ADE: Average Displacement Error
    ade = distances.mean().item()
    
    # FDE: Final Displacement Error
    fde = distances[:, -1].mean().item()
    
    # Miss Rate: 如果任何时间步的距离超过阈值，则认为是 miss
    max_distances = distances.max(dim=1)[0]  # [B]
    miss_rate = (max_distances > miss_threshold).float().mean().item()
    
    return {
        'ADE': ade,
        'FDE': fde,
        'Miss_Rate': miss_rate,
        'Max_Distance': max_distances.max().item(),
        'Mean_Distance': distances.mean().item()
    }


def evaluate_model(args):
    """评估模型"""
    
    # 加载训练参数
    with open(args.args_file, 'r') as f:
        saved_args = json.load(f)
    
    # 创建 args 对象（简化版）
    class Args:
        def __init__(self, d):
            for k, v in d.items():
                if k not in ['state_normalizer', 'observation_normalizer']:
                    setattr(self, k, v)
    
    config = Args(saved_args)
    # 从保存的字典重建 normalizer
    state_norm_dict = saved_args['state_normalizer']
    config.state_normalizer = StateNormalizer(
        mean=state_norm_dict['mean'],
        std=state_norm_dict['std']
    )
    obs_norm_dict = saved_args['observation_normalizer']
    # 将字典中的列表转换为 tensor
    obs_norm_tensor_dict = {}
    for k, v in obs_norm_dict.items():
        obs_norm_tensor_dict[k] = {
            'mean': torch.tensor(v['mean'], dtype=torch.float32),
            'std': torch.tensor(v['std'], dtype=torch.float32)
        }
    config.observation_normalizer = ObservationNormalizer(obs_norm_tensor_dict)
    config.guidance_fn = None
    config.device = args.device
    
    # 加载数据集
    print(f"Loading dataset from {args.data_dir}...")
    eval_dataset = DiffusionPlannerData(
        args.data_dir,
        args.data_list,
        config.agent_num,
        config.predicted_neighbor_num,
        config.future_len
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    print(f"Dataset size: {len(eval_dataset)}")
    
    # 创建模型
    print("Creating model...")
    model = Diffusion_Planner(config)
    model = model.to(config.device)
    model.eval()
    
    # 加载检查点
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=config.device)
    
    if 'ema_state_dict' in checkpoint and args.use_ema:
        state_dict = checkpoint['ema_state_dict']
        print("Using EMA weights")
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
        print("Using model weights")
    else:
        state_dict = checkpoint
        print("Using raw checkpoint")
    
    # 处理 DDP 前缀
    model_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            model_state_dict[k[7:]] = v
        else:
            model_state_dict[k] = v
    
    model.load_state_dict(model_state_dict)
    print("Model loaded successfully!")
    
    # 评估
    print("\nStarting evaluation...")
    all_metrics = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(eval_loader, desc="Evaluating")):
            # 准备输入
            inputs = {
                'ego_current_state': batch[0].to(config.device),
                'neighbor_agents_past': batch[2].to(config.device),
                'lanes': batch[4].to(config.device),
                'lanes_speed_limit': batch[5].to(config.device),
                'lanes_has_speed_limit': batch[6].to(config.device),
                'route_lanes': batch[7].to(config.device),
                'route_lanes_speed_limit': batch[8].to(config.device),
                'route_lanes_has_speed_limit': batch[9].to(config.device),
                'static_objects': batch[10].to(config.device)
            }
            
            # 真实轨迹
            ego_future_gt = batch[1].to(config.device)  # [B, T, 3]
            
            # 转换为 cos/sin 格式
            ego_future_gt = torch.cat([
                ego_future_gt[..., :2],
                torch.stack([
                    ego_future_gt[..., 2].cos(),
                    ego_future_gt[..., 2].sin()
                ], dim=-1)
            ], dim=-1)  # [B, T, 4]
            
            # 归一化输入
            inputs = config.observation_normalizer(inputs)
            
            # 模型推理
            _, outputs = model(inputs)
            predictions = outputs['prediction']  # [B, P, T, 4] - 已经是反归一化后的 ego-centric 坐标
            
            # 只取 ego 车辆的预测 (P=0)
            ego_predictions = predictions[:, 0, :, :]  # [B, T, 4] - (x, y, cos, sin) in ego-centric
            
            # 注意：模型输出已经是反归一化后的 ego-centric 坐标
            # 真实轨迹也是 ego-centric 坐标（从数据集加载）
            # 两者可以直接比较，不需要额外的归一化/反归一化
            
            # 计算指标（都在 ego-centric 坐标系中）
            batch_metrics = compute_metrics(ego_predictions, ego_future_gt, args.miss_threshold)
            all_metrics.append(batch_metrics)
            
            if args.max_batches > 0 and batch_idx >= args.max_batches - 1:
                break
    
    # 聚合指标
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        print(f"{key:20s}: {avg_metrics[key]:.6f}")
    
    print("="*60)
    
    # 保存结果
    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump({
                'checkpoint': args.checkpoint,
                'num_samples': len(eval_loader) * args.batch_size,
                'metrics': avg_metrics,
                'detailed_metrics': all_metrics
            }, f, indent=2)
        print(f"\nResults saved to {args.output_file}")
    
    return avg_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Diffusion-Planner model")
    
    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pth file)')
    parser.add_argument('--args_file', type=str, required=True,
                        help='Path to args.json file from training')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing .npz data files')
    parser.add_argument('--data_list', type=str, required=True,
                        help='JSON file listing data files')
    
    # 可选参数
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--use_ema', action='store_true',
                        help='Use EMA weights if available')
    parser.add_argument('--miss_threshold', type=float, default=2.0,
                        help='Miss rate threshold in meters')
    parser.add_argument('--max_batches', type=int, default=0,
                        help='Maximum number of batches to evaluate (0 = all)')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Path to save evaluation results (JSON)')
    
    args = parser.parse_args()
    
    evaluate_model(args)

