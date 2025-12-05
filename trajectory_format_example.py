#!/usr/bin/env python3
"""
轨迹格式示例和验证脚本

展示不同阶段的轨迹格式，帮助理解数据流转
"""

import numpy as np
import torch


def show_trajectory_formats():
    """展示轨迹在不同阶段的格式"""
    
    print("=" * 80)
    print("轨迹格式示例")
    print("=" * 80)
    
    # ========== 1. 数据集中存储的格式 (.npz 文件) ==========
    print("\n【1. 数据集中存储的格式 (.npz 文件)】")
    print("-" * 80)
    
    # 模拟从 .npz 文件加载的数据
    ego_agent_future_npz = np.array([
        [1.0, 0.0, 0.1],    # t=0: x=1m, y=0m, heading=0.1弧度
        [2.0, 0.1, 0.15],  # t=1: x=2m, y=0.1m, heading=0.15弧度
        [3.0, 0.3, 0.2],   # t=2: x=3m, y=0.3m, heading=0.2弧度
    ], dtype=np.float32)
    
    print(f"格式: [T, 3] = {ego_agent_future_npz.shape}")
    print(f"内容: (x, y, heading) - ego-centric 坐标系")
    print(f"数据类型: {ego_agent_future_npz.dtype}")
    print(f"\n示例数据 (前3个时间步):")
    print(ego_agent_future_npz)
    print(f"\n说明:")
    print(f"  - x, y: 相对于当前ego车辆的位置（米）")
    print(f"  - heading: 朝向角度（弧度），相对于车辆初始朝向")
    
    # ========== 2. Dataset 加载后的格式 ==========
    print("\n【2. Dataset 加载后的格式】")
    print("-" * 80)
    
    # 模拟 Dataset.__getitem__() 的输出
    ego_future_dataset = torch.from_numpy(ego_agent_future_npz)  # [T, 3]
    
    print(f"格式: [T, 3] = {ego_future_dataset.shape}")
    print(f"内容: (x, y, heading) - ego-centric 坐标系")
    print(f"数据类型: {ego_future_dataset.dtype}")
    print(f"\n示例数据:")
    print(ego_future_dataset)
    print(f"\n说明:")
    print(f"  - 与 .npz 文件格式相同")
    print(f"  - 已转换为 torch.Tensor")
    
    # ========== 3. 训练时的格式转换 (heading → cos/sin) ==========
    print("\n【3. 训练时的格式转换 (heading → cos/sin)】")
    print("-" * 80)
    
    # 模拟 train_epoch.py 中的转换
    ego_future_training = torch.cat([
        ego_future_dataset[..., :2],  # [T, 2] (x, y)
        torch.stack([
            ego_future_dataset[..., 2].cos(),  # [T] cos(heading)
            ego_future_dataset[..., 2].sin()   # [T] sin(heading)
        ], dim=-1)  # [T, 2] (cos, sin)
    ], dim=-1)  # [T, 4] (x, y, cos, sin)
    
    print(f"格式: [T, 4] = {ego_future_training.shape}")
    print(f"内容: (x, y, cos, sin) - ego-centric 坐标系")
    print(f"\n转换前 (heading):")
    print(f"  heading = {ego_future_dataset[..., 2].numpy()}")
    print(f"\n转换后 (cos, sin):")
    print(f"  cos = {ego_future_training[..., 2].numpy()}")
    print(f"  sin = {ego_future_training[..., 3].numpy()}")
    print(f"\n验证: cos² + sin² = {((ego_future_training[..., 2]**2 + ego_future_training[..., 3]**2).numpy())}")
    print(f"\n说明:")
    print(f"  - heading 转换为 cos/sin 避免周期性边界问题")
    print(f"  - 更利于神经网络学习")
    
    # ========== 4. 批量格式 (Batch) ==========
    print("\n【4. 批量格式 (Batch)】")
    print("-" * 80)
    
    # 模拟 DataLoader 的输出
    batch_size = 2
    ego_future_batch = ego_future_training.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, T, 4]
    
    print(f"格式: [B, T, 4] = {ego_future_batch.shape}")
    print(f"内容: (x, y, cos, sin) - ego-centric 坐标系")
    print(f"  B (batch_size) = {batch_size}")
    print(f"  T (time_steps) = {ego_future_batch.shape[1]}")
    print(f"  4 (x, y, cos, sin)")
    print(f"\n示例数据 (batch[0]):")
    print(ego_future_batch[0])
    
    # ========== 5. 模型输出格式 ==========
    print("\n【5. 模型输出格式】")
    print("-" * 80)
    
    # 模拟模型输出
    predictions = ego_future_batch.unsqueeze(1)  # [B, P, T, 4] (P=1 for ego)
    ego_predictions = predictions[:, 0, :, :]  # [B, T, 4]
    
    print(f"模型输出格式: [B, P, T, 4] = {predictions.shape}")
    print(f"  B (batch_size) = {predictions.shape[0]}")
    print(f"  P (agents) = {predictions.shape[1]} (1=ego, 其他=neighbors)")
    print(f"  T (time_steps) = {predictions.shape[2]}")
    print(f"  4 (x, y, cos, sin)")
    print(f"\nEgo 预测格式: [B, T, 4] = {ego_predictions.shape}")
    print(f"内容: (x, y, cos, sin) - ego-centric 坐标系，反归一化后")
    print(f"\n说明:")
    print(f"  - 模型输出已经是反归一化后的")
    print(f"  - 在 ego-centric 坐标系中")
    print(f"  - 格式为 (x, y, cos, sin)")
    
    # ========== 6. 评估时的格式 ==========
    print("\n【6. 评估时的格式】")
    print("-" * 80)
    
    # 模拟评估时的格式
    ego_future_gt_eval = torch.cat([
        ego_future_dataset[..., :2],  # [T, 2] (x, y)
        torch.stack([
            ego_future_dataset[..., 2].cos(),  # [T] cos(heading)
            ego_future_dataset[..., 2].sin()   # [T] sin(heading)
        ], dim=-1)  # [T, 2] (cos, sin)
    ], dim=-1)  # [T, 4] (x, y, cos, sin)
    ego_future_gt_eval = ego_future_gt_eval.unsqueeze(0)  # [1, T, 4]
    
    print(f"真实轨迹格式: [B, T, 4] = {ego_future_gt_eval.shape}")
    print(f"预测轨迹格式: [B, T, 4] = {ego_predictions.shape}")
    print(f"内容: (x, y, cos, sin) - ego-centric 坐标系")
    print(f"\n评估计算:")
    print(f"  - 只使用 x, y 坐标计算距离")
    print(f"  - 忽略 cos, sin (heading)")
    
    # 模拟 compute_metrics
    pred_xy = ego_predictions[..., :2]  # [B, T, 2] (x, y)
    target_xy = ego_future_gt_eval[..., :2]  # [B, T, 2] (x, y)
    distances = torch.norm(pred_xy - target_xy, dim=-1)  # [B, T]
    
    print(f"\n距离计算:")
    print(f"  pred_xy: {pred_xy.shape}")
    print(f"  target_xy: {target_xy.shape}")
    print(f"  distances: {distances.shape}")
    print(f"  每个时间步的距离: {distances[0].numpy()}")
    
    # ========== 7. 坐标系统对比 ==========
    print("\n【7. 坐标系统对比】")
    print("-" * 80)
    
    print("Ego-centric 坐标系:")
    print("  - 原点: 当前 ego 车辆位置 (0, 0)")
    print("  - x 轴: 车辆前进方向")
    print("  - y 轴: 车辆左侧方向")
    print("  - heading: 相对于车辆初始朝向的角度")
    print("\n示例:")
    print("  绝对坐标: ego 在 (100, 50)，heading=π/4")
    print("  Ego-centric: 所有位置相对于 (0, 0)，heading 相对于 0")
    
    print("\n绝对坐标系:")
    print("  - 原点: 地图原点")
    print("  - x, y: 全局坐标（米）")
    print("  - heading: 全局朝向角度")
    
    # ========== 8. 格式转换总结 ==========
    print("\n【8. 格式转换总结】")
    print("-" * 80)
    
    print("数据流转:")
    print("  .npz 文件")
    print("    ↓ [T, 3] (x, y, heading) - ego-centric")
    print("  Dataset.__getitem__()")
    print("    ↓ [T, 3] (x, y, heading) - ego-centric")
    print("  train_epoch.py / evaluate_model.py")
    print("    ↓ heading → cos/sin")
    print("    ↓ [T, 4] (x, y, cos, sin) - ego-centric")
    print("  DataLoader")
    print("    ↓ [B, T, 4] (x, y, cos, sin) - ego-centric")
    print("  模型推理")
    print("    ↓ [B, T, 4] (x, y, cos, sin) - ego-centric, 反归一化")
    print("  compute_metrics()")
    print("    ↓ 只使用 [..., :2] (x, y)")
    print("    ↓ ADE, FDE, Miss Rate")
    
    print("\n" + "=" * 80)
    print("格式说明完成！")
    print("=" * 80)


if __name__ == "__main__":
    show_trajectory_formats()

