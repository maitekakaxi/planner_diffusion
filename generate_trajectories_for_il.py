#!/usr/bin/env python3
"""
使用训练好的 Diffusion-Planner 模型生成轨迹，用于模仿学习 (Imitation Learning) 和强化学习 (RL)

输出格式：
- 轨迹数据：包含状态、动作、奖励等信息
- 适合用于 BC (Behavioral Cloning)、GAIL、或其他模仿学习算法
- 也可以作为 RL 的专家演示数据

用法：
    python generate_trajectories_for_il.py \
        --checkpoint <checkpoint_path> \
        --args_file <args_json_path> \
        --data_dir <data_directory> \
        --data_list <data_list_json> \
        --output_dir <output_directory> \
        --batch_size 32 \
        --num_samples 10000
"""

import argparse
import json
import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List, Tuple

from diffusion_planner.model.diffusion_planner import Diffusion_Planner
from diffusion_planner.utils.dataset import DiffusionPlannerData
from diffusion_planner.utils.normalizer import StateNormalizer, ObservationNormalizer


class Config:
    """从 args.json 加载配置"""
    def __init__(self, args_dict):
        for k, v in args_dict.items():
            setattr(self, k, v)
        
        # 初始化归一化器
        self.state_normalizer = StateNormalizer(
            self.state_normalizer['mean'],
            self.state_normalizer['std']
        )
        self.observation_normalizer = ObservationNormalizer({
            k: {
                'mean': torch.as_tensor(v['mean']),
                'std': torch.as_tensor(v['std'])
            } for k, v in self.observation_normalizer.items()
        })
        self.guidance_fn = None


def generate_trajectory_batch(
    model: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    config: Config,
    device: str
) -> np.ndarray:
    """
    生成一批轨迹
    
    Args:
        model: 训练好的 Diffusion-Planner 模型
        inputs: 模型输入字典
        config: 配置对象
        device: 设备 ('cuda' 或 'cpu')
    
    Returns:
        trajectories: [B, T, 4] numpy array, (x, y, cos, sin) in ego-centric coordinates
    """
    model.eval()
    with torch.no_grad():
        # 归一化输入
        normalized_inputs = config.observation_normalizer(inputs)
        
        # 模型推理（自动采样）
        _, outputs = model(normalized_inputs)
        
        # 提取预测轨迹: [B, P, T, 4]
        predictions = outputs['prediction']  # 已经是反归一化后的
        
        # 只取 ego 车辆的预测 (P=0)
        ego_trajectories = predictions[:, 0, :, :].cpu().numpy()  # [B, T, 4]
        
        return ego_trajectories


def convert_to_absolute_coordinates(
    trajectories: np.ndarray,
    ego_current_states: np.ndarray
) -> np.ndarray:
    """
    将 ego-centric 坐标转换为绝对坐标
    
    Args:
        trajectories: [B, T, 4] (x, y, cos, sin) in ego-centric
        ego_current_states: [B, 3] (x, y, heading) in absolute coordinates
    
    Returns:
        absolute_trajectories: [B, T, 3] (x, y, heading) in absolute coordinates
    """
    B, T, _ = trajectories.shape
    
    # 提取 ego 的初始位置和朝向
    ego_x = ego_current_states[:, 0:1]  # [B, 1]
    ego_y = ego_current_states[:, 1:2]  # [B, 1]
    ego_heading = ego_current_states[:, 2:3]  # [B, 1]
    
    # 提取相对坐标
    rel_x = trajectories[:, :, 0]  # [B, T]
    rel_y = trajectories[:, :, 1]  # [B, T]
    rel_cos = trajectories[:, :, 2]  # [B, T]
    rel_sin = trajectories[:, :, 3]  # [B, T]
    rel_heading = np.arctan2(rel_sin, rel_cos)  # [B, T]
    
    # 旋转矩阵
    cos_h = np.cos(ego_heading)  # [B, 1]
    sin_h = np.sin(ego_heading)  # [B, 1]
    
    # 旋转相对坐标到绝对坐标
    abs_x = ego_x + rel_x * cos_h - rel_y * sin_h  # [B, T]
    abs_y = ego_y + rel_x * sin_h + rel_y * cos_h  # [B, T]
    abs_heading = ego_heading + rel_heading  # [B, T]
    
    # 组合结果
    absolute_trajectories = np.stack([abs_x, abs_y, abs_heading], axis=-1)  # [B, T, 3]
    
    return absolute_trajectories


def format_for_imitation_learning(
    trajectories: np.ndarray,
    observations: Dict[str, np.ndarray],
    metadata: List[Dict]
) -> List[Dict]:
    """
    将轨迹格式化为适合模仿学习的格式
    
    Args:
        trajectories: [B, T, 3] 绝对坐标轨迹 (x, y, heading)
        observations: 观察数据字典
        metadata: 每个样本的元数据
    
    Returns:
        formatted_data: 格式化的数据列表，每个元素包含：
            - state: 当前状态（观察）
            - action: 动作（下一个状态或速度/转向）
            - next_state: 下一个状态
            - trajectory: 完整轨迹
            - metadata: 元数据
    """
    formatted_data = []
    B, T, _ = trajectories.shape
    
    for b in range(B):
        traj = trajectories[b]  # [T, 3]
        meta = metadata[b] if b < len(metadata) else {}
        
        # 提取初始状态（观察）
        initial_state = {
            'ego_position': traj[0, :2].tolist(),  # [x, y]
            'ego_heading': float(traj[0, 2]),
            'neighbor_agents': observations.get('neighbor_agents_past', [])[b].tolist() if 'neighbor_agents_past' in observations else [],
            'lanes': observations.get('lanes', [])[b].tolist() if 'lanes' in observations else [],
        }
        
        # 完整轨迹
        trajectory = {
            'positions': traj[:, :2].tolist(),  # [T, 2] (x, y)
            'headings': traj[:, 2].tolist(),     # [T] heading
        }
        
        # 动作序列（可以定义为速度、转向角，或下一个状态）
        actions = []
        for t in range(T - 1):
            # 计算速度（位移/时间步）
            dt = 0.1  # 假设每个时间步 0.1 秒
            dx = traj[t+1, 0] - traj[t, 0]
            dy = traj[t+1, 1] - traj[t, 1]
            velocity = np.sqrt(dx**2 + dy**2) / dt
            
            # 计算转向角（heading 变化）
            dheading = traj[t+1, 2] - traj[t, 2]
            # 归一化到 [-π, π]
            dheading = np.arctan2(np.sin(dheading), np.cos(dheading))
            
            actions.append({
                'velocity': float(velocity),
                'steering_angle': float(dheading),
                'next_position': traj[t+1, :2].tolist(),
                'next_heading': float(traj[t+1, 2])
            })
        
        formatted_data.append({
            'initial_state': initial_state,
            'trajectory': trajectory,
            'actions': actions,
            'metadata': meta
        })
    
    return formatted_data


def generate_trajectories(args):
    """主函数：生成轨迹"""
    
    print("=" * 60)
    print("轨迹生成器 - 用于模仿学习和强化学习")
    print("=" * 60)
    
    # 1. 加载配置
    print(f"\n[1/6] 加载配置从 {args.args_file}...")
    with open(args.args_file, 'r') as f:
        saved_args = json.load(f)
    
    config = Config(saved_args)
    config.device = args.device
    
    # 2. 加载数据集
    print(f"\n[2/6] 加载数据集从 {args.data_dir}...")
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
    else:
        dataset_size = len(dataset)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )
    
    print(f"数据集大小: {dataset_size}")
    
    # 3. 创建模型
    print(f"\n[3/6] 创建模型...")
    model = Diffusion_Planner(config)
    model = model.to(config.device)
    model.eval()
    
    # 4. 加载检查点
    print(f"\n[4/6] 加载检查点从 {args.checkpoint}...")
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
    
    # 5. 生成轨迹
    print(f"\n[5/6] 生成轨迹...")
    all_trajectories = []
    all_observations = []
    all_metadata = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="生成轨迹")):
            if args.max_batches > 0 and batch_idx >= args.max_batches:
                break
            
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
            
            # 提取 ego 当前状态（用于坐标转换）
            ego_current_states = batch[0][:, :3].cpu().numpy()  # [B, 3] (x, y, heading)
            
            # 生成轨迹
            trajectories = generate_trajectory_batch(model, inputs, config, config.device)
            
            # 转换为绝对坐标
            if args.output_format == 'absolute':
                trajectories_abs = convert_to_absolute_coordinates(
                    trajectories, ego_current_states
                )
            else:
                # ego-centric 格式，转换为 (x, y, heading)
                trajectories_abs = np.concatenate([
                    trajectories[:, :, :2],  # x, y
                    np.arctan2(trajectories[:, :, 3], trajectories[:, :, 2])[..., None]  # heading
                ], axis=-1)
            
            # 保存观察数据
            observations = {
                'neighbor_agents_past': batch[2].cpu().numpy(),
                'lanes': batch[4].cpu().numpy(),
            }
            
            # 元数据
            metadata = [
                {
                    'batch_idx': batch_idx,
                    'sample_idx': batch_idx * args.batch_size + i,
                    'data_file': dataset.data_list[batch_idx * args.batch_size + i] if hasattr(dataset, 'data_list') else f"sample_{batch_idx * args.batch_size + i}"
                }
                for i in range(len(trajectories_abs))
            ]
            
            all_trajectories.append(trajectories_abs)
            all_observations.append(observations)
            all_metadata.extend(metadata)
    
    # 合并所有批次
    all_trajectories = np.concatenate(all_trajectories, axis=0)  # [N, T, 3]
    
    print(f"生成了 {len(all_trajectories)} 条轨迹")
    
    # 6. 保存结果
    print(f"\n[6/6] 保存结果到 {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.output_format == 'imitation_learning':
        # 格式化为模仿学习格式
        formatted_data = format_for_imitation_learning(
            all_trajectories,
            {
                'neighbor_agents_past': np.concatenate([obs['neighbor_agents_past'] for obs in all_observations], axis=0),
                'lanes': np.concatenate([obs['lanes'] for obs in all_observations], axis=0),
            },
            all_metadata
        )
        
        # 保存为 JSON
        output_file = os.path.join(args.output_dir, 'trajectories_for_il.json')
        with open(output_file, 'w') as f:
            json.dump(formatted_data, f, indent=2)
        print(f"保存到: {output_file}")
        
        # 也保存为 pickle（更快）
        output_file_pkl = os.path.join(args.output_dir, 'trajectories_for_il.pkl')
        with open(output_file_pkl, 'wb') as f:
            pickle.dump(formatted_data, f)
        print(f"保存到: {output_file_pkl}")
    
    else:
        # 保存原始轨迹数据
        output_file = os.path.join(args.output_dir, 'trajectories.npz')
        np.savez(
            output_file,
            trajectories=all_trajectories,
            metadata=all_metadata
        )
        print(f"保存到: {output_file}")
    
    # 保存统计信息
    stats = {
        'num_trajectories': len(all_trajectories),
        'trajectory_length': all_trajectories.shape[1],
        'checkpoint': args.checkpoint,
        'args_file': args.args_file,
        'data_dir': args.data_dir,
        'output_format': args.output_format
    }
    
    stats_file = os.path.join(args.output_dir, 'generation_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"统计信息保存到: {stats_file}")
    
    print("\n" + "=" * 60)
    print("轨迹生成完成！")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成轨迹用于模仿学习和强化学习")
    
    # 必需参数
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径 (.pth 文件)')
    parser.add_argument('--args_file', type=str, required=True,
                        help='训练参数文件 (args.json)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录（包含 .npz 文件）')
    parser.add_argument('--data_list', type=str, required=True,
                        help='数据列表 JSON 文件')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录')
    
    # 可选参数
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--use_ema', action='store_true',
                        help='使用 EMA 权重（如果可用）')
    parser.add_argument('--num_samples', type=int, default=-1,
                        help='生成轨迹数量（-1 表示全部）')
    parser.add_argument('--max_batches', type=int, default=-1,
                        help='最大批次数量（-1 表示全部）')
    parser.add_argument('--output_format', type=str, default='imitation_learning',
                        choices=['imitation_learning', 'absolute', 'ego_centric'],
                        help='输出格式')
    
    args = parser.parse_args()
    generate_trajectories(args)

