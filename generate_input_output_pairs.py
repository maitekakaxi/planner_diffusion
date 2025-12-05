#!/usr/bin/env python3
"""
生成输入-输出配对数据，用于强化学习

功能：
1. 从数据集读取输入数据（完整11维格式）
2. 使用模型推理得到输出轨迹（4维）
3. 保存输入-输出配对数据

数据格式：
- 输入：neighbor_agents_past [32, 21, 11], lanes, static_objects 等
- 输出：
  - predicted_trajectory [80, 4] (x, y, cos, sin) - 模型预测
  - ego_future_gt [80, 4] (x, y, cos, sin) - Ground Truth

用法：
    # 使用训练数据集（推荐，用于强化学习数据准备）
    python generate_input_output_pairs.py \
        --checkpoint <checkpoint_path> \
        --args_file <args_json_path> \
        --data_dir <data_directory> \
        --data_list diffusion_planner_training_local.json \
        --output_dir <output_directory> \
        --batch_size 32 \
        --num_samples 10000 \
        --seed 42
    
    注意：
    - --data_list 通常使用训练数据集 (diffusion_planner_training_local.json)
    - 也可以使用验证/测试数据集，根据需要选择
"""

import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.dataset import DiffusionPlannerData
from diffusion_planner.utils.normalizer import StateNormalizer, ObservationNormalizer


class Config:
    """从 args.json 加载配置"""
    def __init__(self, args_dict):
        # 先保存归一化器数据（在设置其他属性之前）
        state_normalizer_dict = args_dict.get('state_normalizer', {})
        observation_normalizer_dict = args_dict.get('observation_normalizer', {})
        
        # 设置其他属性
        for k, v in args_dict.items():
            if k not in ['state_normalizer', 'observation_normalizer']:
                setattr(self, k, v)
        
        # 初始化归一化器
        self.state_normalizer = StateNormalizer(
            state_normalizer_dict.get('mean', [0.0] * 4),
            state_normalizer_dict.get('std', [1.0] * 4)
        )
        self.observation_normalizer = ObservationNormalizer({
            k: {
                'mean': torch.as_tensor(v['mean']),
                'std': torch.as_tensor(v['std'])
            } for k, v in observation_normalizer_dict.items()
        })
        self.guidance_fn = None


def generate_input_output_pairs(args):
    """生成输入-输出配对数据"""
    
    print("=" * 60)
    print("生成输入-输出配对数据（用于强化学习）")
    print("=" * 60)
    
    # 1. 设置随机种子（确保输出确定性）
    if args.seed is not None:
        print(f"\n[1/7] 设置随机种子: {args.seed}")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    # 2. 加载训练参数
    print(f"\n[2/7] 加载配置从 {args.args_file}...")
    with open(args.args_file, 'r') as f:
        saved_args = json.load(f)
    
    config = Config(saved_args)
    config.device = args.device
    
    # 3. 加载数据集
    print(f"\n[3/7] 加载数据集从 {args.data_dir}...")
    print(f"数据列表文件: {args.data_list}")
    print(f"注意: 通常使用训练数据集 (如 diffusion_planner_training_local.json)")
    print(f"     也可以使用验证/测试数据集，根据需要选择")
    dataset = DiffusionPlannerData(
        args.data_dir,
        args.data_list,
        config.agent_num,
        config.predicted_neighbor_num,
        config.future_len
    )
    
    # 限制数据集大小（如果指定）
    if args.num_samples > 0:
        dataset_size = min(len(dataset), args.num_samples)
        indices = torch.randperm(len(dataset))[:dataset_size].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"限制数据集大小: {dataset_size}")
    else:
        dataset_size = len(dataset)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # 不shuffle，保持顺序
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    print(f"数据集大小: {dataset_size}")
    print(f"批次数量: {len(dataloader)}")
    
    # 4. 创建模型
    print(f"\n[4/7] 创建模型...")
    model = Diffusion_Planner(config)
    model = model.to(config.device)
    model.eval()
    
    # 5. 加载检查点
    print(f"\n[5/7] 加载检查点从 {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=config.device)
    
    if 'ema_state_dict' in checkpoint and args.use_ema:
        state_dict = checkpoint['ema_state_dict']
        print("使用 EMA 权重")
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
        print("使用模型权重")
    else:
        state_dict = checkpoint
        print("使用原始检查点")
    
    # 处理 DDP 前缀
    model_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            model_state_dict[k[7:]] = v
        else:
            model_state_dict[k] = v
    
    model.load_state_dict(model_state_dict)
    print("模型加载成功！")
    
    # 6. 生成输入-输出配对
    print(f"\n[6/7] 生成输入-输出配对...")
    all_pairs = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="生成数据")):
            if args.max_batches > 0 and batch_idx >= args.max_batches:
                break
            
            # 准备输入（完整11维格式，从数据集读取）
            # batch结构参考 train_epoch.py:
            # batch[0]: ego_current_state
            # batch[1]: ego_future_gt (ground truth，这里不使用)
            # batch[2]: neighbor_agents_past [B, 32, 21, 11] - 完整11维！
            # batch[3]: neighbors_future_gt (ground truth，这里不使用)
            # batch[4]: lanes
            # batch[5]: lanes_speed_limit
            # batch[6]: lanes_has_speed_limit
            # batch[7]: route_lanes
            # batch[8]: route_lanes_speed_limit
            # batch[9]: route_lanes_has_speed_limit
            # batch[10]: static_objects
            
            # 保存原始输入数据（归一化前）
            raw_inputs = {
                'ego_current_state': batch[0].cpu().numpy(),           # [B, 10]
                'neighbor_agents_past': batch[2].cpu().numpy(),        # [B, 32, 21, 11] - 完整11维！
                'lanes': batch[4].cpu().numpy(),                       # [B, 70, 20, 12]
                'lanes_speed_limit': batch[5].cpu().numpy(),           # [B, 70, 1]
                'lanes_has_speed_limit': batch[6].cpu().numpy(),       # [B, 70, 1]
                'route_lanes': batch[7].cpu().numpy(),                 # [B, 25, 20, 12]
                'route_lanes_speed_limit': batch[8].cpu().numpy(),     # [B, 25, 1]
                'route_lanes_has_speed_limit': batch[9].cpu().numpy(), # [B, 25, 1]
                'static_objects': batch[10].cpu().numpy(),             # [B, 5, 10]
            }
            
            # 保存 ground truth 轨迹 (ego_future_gt)
            # batch[1] 是 [B, T, 3] (x, y, heading) in ego-centric
            ego_future_gt_raw = batch[1].cpu().numpy()  # [B, 80, 3] (x, y, heading)
            
            # 转换为 (x, y, cos, sin) 格式，与预测轨迹格式一致
            # 使用 torch 的方式转换，然后转回 numpy（与 evaluate_model.py 保持一致）
            ego_future_gt_tensor = batch[1].to(config.device)  # [B, 80, 3]
            ego_future_gt_tensor = torch.cat([
                ego_future_gt_tensor[..., :2],  # [B, 80, 2] (x, y)
                torch.stack([
                    ego_future_gt_tensor[..., 2].cos(),  # [B, 80] cos(heading)
                    ego_future_gt_tensor[..., 2].sin()   # [B, 80] sin(heading)
                ], dim=-1)  # [B, 80, 2] (cos, sin)
            ], dim=-1)  # [B, 80, 4] (x, y, cos, sin)
            ego_future_gt = ego_future_gt_tensor.cpu().numpy()
            
            # 准备模型输入（需要转换到device并归一化）
            model_inputs = {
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
            
            # 归一化输入（模型需要归一化的输入）
            normalized_inputs = config.observation_normalizer(model_inputs)
            
            # 模型推理（从噪声采样生成轨迹）
            _, outputs = model(normalized_inputs)
            predictions = outputs['prediction']  # [B, 11, 80, 4] - 已经是反归一化后的
            
            # 只取 ego 车辆的预测 (P=0)
            ego_predictions = predictions[:, 0, :, :].cpu().numpy()  # [B, 80, 4] (x, y, cos, sin)
            
            # 为每个样本创建输入-输出对
            batch_size = ego_predictions.shape[0]
            for i in range(batch_size):
                # 获取样本索引
                sample_idx = batch_idx * args.batch_size + i
                
                # 获取原始数据文件名（如果有）
                if hasattr(dataset, 'data_list'):
                    if isinstance(dataset, torch.utils.data.Subset):
                        actual_idx = dataset.indices[sample_idx]
                        data_file = dataset.dataset.data_list[actual_idx]
                    else:
                        data_file = dataset.data_list[sample_idx]
                else:
                    data_file = f"sample_{sample_idx}"
                
                # 创建输入-输出对
                pair = {
                    # 输入数据（完整11维格式，未归一化）
                    'input': {
                        'ego_current_state': raw_inputs['ego_current_state'][i],           # [10]
                        'neighbor_agents_past': raw_inputs['neighbor_agents_past'][i],     # [32, 21, 11] - 完整11维！
                        'lanes': raw_inputs['lanes'][i],                                   # [70, 20, 12]
                        'lanes_speed_limit': raw_inputs['lanes_speed_limit'][i],           # [70, 1]
                        'lanes_has_speed_limit': raw_inputs['lanes_has_speed_limit'][i],   # [70, 1]
                        'route_lanes': raw_inputs['route_lanes'][i],                      # [25, 20, 12]
                        'route_lanes_speed_limit': raw_inputs['route_lanes_speed_limit'][i], # [25, 1]
                        'route_lanes_has_speed_limit': raw_inputs['route_lanes_has_speed_limit'][i], # [25, 1]
                        'static_objects': raw_inputs['static_objects'][i],                 # [5, 10]
                    },
                    
                    # 输出数据
                    'output': {
                        'predicted_trajectory': ego_predictions[i],  # [80, 4] (x, y, cos, sin) in ego-centric - 模型预测
                        'ego_future_gt': ego_future_gt[i],           # [80, 4] (x, y, cos, sin) in ego-centric - Ground Truth
                    },
                    
                    # 元数据
                    'metadata': {
                        'sample_idx': sample_idx,
                        'batch_idx': batch_idx,
                        'data_file': data_file,
                        'seed': args.seed,
                        'checkpoint': args.checkpoint,
                    }
                }
                
                all_pairs.append(pair)
    
    print(f"\n生成了 {len(all_pairs)} 个输入-输出对")
    
    # 7. 保存结果
    print(f"\n[7/7] 保存结果到 {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存为 .npz 格式（高效，适合numpy数组）
    output_file_npz = os.path.join(args.output_dir, 'input_output_pairs.npz')
    
    # 将数据组织为数组格式
    num_samples = len(all_pairs)
    
    # 输入数据
    ego_current_states = np.array([pair['input']['ego_current_state'] for pair in all_pairs])
    neighbor_agents_past = np.array([pair['input']['neighbor_agents_past'] for pair in all_pairs])
    lanes = np.array([pair['input']['lanes'] for pair in all_pairs])
    lanes_speed_limit = np.array([pair['input']['lanes_speed_limit'] for pair in all_pairs])
    lanes_has_speed_limit = np.array([pair['input']['lanes_has_speed_limit'] for pair in all_pairs])
    route_lanes = np.array([pair['input']['route_lanes'] for pair in all_pairs])
    route_lanes_speed_limit = np.array([pair['input']['route_lanes_speed_limit'] for pair in all_pairs])
    route_lanes_has_speed_limit = np.array([pair['input']['route_lanes_has_speed_limit'] for pair in all_pairs])
    static_objects = np.array([pair['input']['static_objects'] for pair in all_pairs])
    
    # 输出数据
    predicted_trajectories = np.array([pair['output']['predicted_trajectory'] for pair in all_pairs])
    ego_future_gt_trajectories = np.array([pair['output']['ego_future_gt'] for pair in all_pairs])
    
    # 元数据（保存为列表）
    metadata_list = [pair['metadata'] for pair in all_pairs]
    
    # 保存为 .npz
    np.savez(
        output_file_npz,
        # 输入
        ego_current_state=ego_current_states,              # [N, 10]
        neighbor_agents_past=neighbor_agents_past,         # [N, 32, 21, 11] - 完整11维！
        lanes=lanes,                                       # [N, 70, 20, 12]
        lanes_speed_limit=lanes_speed_limit,               # [N, 70, 1]
        lanes_has_speed_limit=lanes_has_speed_limit,       # [N, 70, 1]
        route_lanes=route_lanes,                           # [N, 25, 20, 12]
        route_lanes_speed_limit=route_lanes_speed_limit,   # [N, 25, 1]
        route_lanes_has_speed_limit=route_lanes_has_speed_limit, # [N, 25, 1]
        static_objects=static_objects,                     # [N, 5, 10]
        # 输出
        predicted_trajectory=predicted_trajectories,       # [N, 80, 4] (x, y, cos, sin) - 模型预测
        ego_future_gt=ego_future_gt_trajectories,          # [N, 80, 4] (x, y, cos, sin) - Ground Truth
        # 元数据（保存为JSON字符串，因为npz不支持字典列表）
        metadata=json.dumps(metadata_list)
    )
    
    print(f"保存到: {output_file_npz}")
    print(f"  - 输入维度:")
    print(f"    - ego_current_state: {ego_current_states.shape}")
    print(f"    - neighbor_agents_past: {neighbor_agents_past.shape} (完整11维！)")
    print(f"    - lanes: {lanes.shape}")
    print(f"    - static_objects: {static_objects.shape}")
    print(f"  - 输出维度:")
    print(f"    - predicted_trajectory: {predicted_trajectories.shape} (模型预测)")
    print(f"    - ego_future_gt: {ego_future_gt_trajectories.shape} (Ground Truth)")
    
    # 也保存为 JSON 格式（便于查看和调试）
    output_file_json = os.path.join(args.output_dir, 'input_output_pairs.json')
    # 注意：JSON格式可能很大，只保存前几个样本作为示例
    sample_pairs = all_pairs[:min(10, len(all_pairs))]
    # 将numpy数组转换为列表
    json_data = []
    for pair in sample_pairs:
        json_pair = {
            'input': {k: v.tolist() if isinstance(v, np.ndarray) else v 
                     for k, v in pair['input'].items()},
            'output': {k: v.tolist() if isinstance(v, np.ndarray) else v 
                      for k, v in pair['output'].items()},
            'metadata': pair['metadata']
        }
        json_data.append(json_pair)
    
    with open(output_file_json, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"保存示例到: {output_file_json} (前10个样本)")
    
    # 保存统计信息
    stats = {
        'num_pairs': len(all_pairs),
        'input_shapes': {
            'ego_current_state': list(ego_current_states.shape),
            'neighbor_agents_past': list(neighbor_agents_past.shape),
            'lanes': list(lanes.shape),
            'static_objects': list(static_objects.shape),
        },
        'output_shapes': {
            'predicted_trajectory': list(predicted_trajectories.shape),
            'ego_future_gt': list(ego_future_gt_trajectories.shape),
        },
        'checkpoint': args.checkpoint,
        'args_file': args.args_file,
        'data_dir': args.data_dir,
        'seed': args.seed,
        'use_ema': args.use_ema,
    }
    
    stats_file = os.path.join(args.output_dir, 'generation_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"统计信息保存到: {stats_file}")
    
    print("\n" + "=" * 60)
    print("输入-输出配对数据生成完成！")
    print("=" * 60)
    print(f"\n数据文件: {output_file_npz}")
    print(f"使用方式:")
    print(f"  data = np.load('{output_file_npz}')")
    print(f"  inputs = {{")
    print(f"      'neighbor_agents_past': data['neighbor_agents_past'],  # [N, 32, 21, 11]")
    print(f"      'lanes': data['lanes'],")
    print(f"      'static_objects': data['static_objects'],")
    print(f"      ...")
    print(f"  }}")
    print(f"  predicted = data['predicted_trajectory']  # [N, 80, 4] - 模型预测")
    print(f"  ground_truth = data['ego_future_gt']      # [N, 80, 4] - Ground Truth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成输入-输出配对数据（用于强化学习）")
    
    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径 (.pth 文件)')
    parser.add_argument('--args_file', type=str, required=True,
                        help='训练参数文件 (args.json)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录（包含 .npz 文件）')
    parser.add_argument('--data_list', type=str, required=True,
                        help='数据列表 JSON 文件 (通常使用训练数据集，如 diffusion_planner_training_local.json)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录')
    
    # 可选参数
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--num_samples', type=int, default=-1,
                        help='生成样本数量 (-1=全部)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载工作线程数')
    parser.add_argument('--use_ema', action='store_true',
                        help='使用 EMA 权重（如果可用）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子（用于确保输出确定性）')
    parser.add_argument('--max_batches', type=int, default=0,
                        help='最大批次数量 (0=全部)')
    
    args = parser.parse_args()
    
    generate_input_output_pairs(args)

