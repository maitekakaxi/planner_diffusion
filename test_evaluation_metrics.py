#!/usr/bin/env python3
"""
测试评估指标计算的正确性

测试用例：
1. 两个完全相同的轨迹 → ADE=0, FDE=0
2. 已知距离的轨迹对 → 验证计算结果
3. 边界情况测试
"""

import torch
import numpy as np
from evaluate_model import compute_metrics


def test_identical_trajectories():
    """测试1: 两个完全相同的轨迹，ADE和FDE应该为0"""
    print("=" * 60)
    print("测试1: 完全相同的轨迹")
    print("=" * 60)
    
    # 创建两个完全相同的轨迹
    B, T = 2, 80  # batch_size=2, time_steps=80
    trajectory = torch.randn(B, T, 4)  # (x, y, cos, sin)
    
    predictions = trajectory.clone()
    targets = trajectory.clone()
    
    metrics = compute_metrics(predictions, targets, miss_threshold=2.0)
    
    print(f"预测轨迹形状: {predictions.shape}")
    print(f"目标轨迹形状: {targets.shape}")
    print(f"\n评估结果:")
    print(f"  ADE: {metrics['ADE']:.10f}")
    print(f"  FDE: {metrics['FDE']:.10f}")
    print(f"  Miss Rate: {metrics['Miss_Rate']:.10f}")
    print(f"  Max Distance: {metrics['Max_Distance']:.10f}")
    
    # 验证
    assert abs(metrics['ADE']) < 1e-6, f"ADE应该为0，但得到 {metrics['ADE']}"
    assert abs(metrics['FDE']) < 1e-6, f"FDE应该为0，但得到 {metrics['FDE']}"
    assert metrics['Miss_Rate'] == 0.0, f"Miss Rate应该为0，但得到 {metrics['Miss_Rate']}"
    print("✅ 测试通过: ADE=0, FDE=0, Miss Rate=0")
    print()


def test_known_distance():
    """测试2: 已知距离的轨迹对"""
    print("=" * 60)
    print("测试2: 已知距离的轨迹对")
    print("=" * 60)
    
    B, T = 1, 80
    # 创建预测轨迹: 从 (0, 0) 开始，每个时间步移动 (1, 0)
    predictions = torch.zeros(B, T, 4)
    for t in range(T):
        predictions[0, t, 0] = t * 1.0  # x = t
        predictions[0, t, 1] = 0.0      # y = 0
        predictions[0, t, 2] = 1.0      # cos = 1 (朝向x轴)
        predictions[0, t, 3] = 0.0      # sin = 0
    
    # 创建目标轨迹: 从 (0, 0) 开始，每个时间步移动 (1, 1)
    targets = torch.zeros(B, T, 4)
    for t in range(T):
        targets[0, t, 0] = t * 1.0      # x = t
        targets[0, t, 1] = t * 1.0      # y = t (与预测轨迹相差 t 在y方向)
        targets[0, t, 2] = 1.0           # cos = 1
        targets[0, t, 3] = 0.0          # sin = 0
    
    metrics = compute_metrics(predictions, targets, miss_threshold=2.0)
    
    print(f"预测轨迹: 沿x轴移动，y=0")
    print(f"目标轨迹: 沿对角线移动，y=x")
    print(f"\n评估结果:")
    print(f"  ADE: {metrics['ADE']:.6f}")
    print(f"  FDE: {metrics['FDE']:.6f}")
    print(f"  Miss Rate: {metrics['Miss_Rate']:.6f}")
    
    # 理论计算
    # 每个时间步t，预测在(t, 0)，目标在(t, t)
    # 距离 = sqrt((t-t)² + (0-t)²) = t
    # ADE = mean([0, 1, 2, ..., 79]) = 79/2 = 39.5
    # FDE = 79 (最后一个时间步的距离)
    expected_ade = np.mean([t for t in range(T)])
    expected_fde = T - 1
    
    print(f"\n理论值:")
    print(f"  ADE: {expected_ade:.6f}")
    print(f"  FDE: {expected_fde:.6f}")
    
    # 验证（允许小的数值误差）
    assert abs(metrics['ADE'] - expected_ade) < 1e-5, \
        f"ADE应该为{expected_ade}，但得到 {metrics['ADE']}"
    assert abs(metrics['FDE'] - expected_fde) < 1e-5, \
        f"FDE应该为{expected_fde}，但得到 {metrics['FDE']}"
    print("✅ 测试通过: ADE和FDE与理论值一致")
    print()


def test_constant_offset():
    """测试3: 恒定偏移的轨迹"""
    print("=" * 60)
    print("测试3: 恒定偏移的轨迹")
    print("=" * 60)
    
    B, T = 1, 80
    offset = 5.0  # 恒定偏移5米
    
    # 创建预测轨迹
    predictions = torch.randn(B, T, 4)
    predictions[0, :, 0] = torch.arange(T, dtype=torch.float32)  # x坐标
    predictions[0, :, 1] = 0.0  # y坐标
    predictions[0, :, 2] = 1.0  # cos
    predictions[0, :, 3] = 0.0  # sin
    
    # 创建目标轨迹：y方向偏移offset
    targets = predictions.clone()
    targets[0, :, 1] = offset  # y坐标偏移
    
    metrics = compute_metrics(predictions, targets, miss_threshold=2.0)
    
    print(f"恒定偏移: {offset} 米（y方向）")
    print(f"\n评估结果:")
    print(f"  ADE: {metrics['ADE']:.6f}")
    print(f"  FDE: {metrics['FDE']:.6f}")
    print(f"  Miss Rate: {metrics['Miss_Rate']:.6f}")
    
    # 理论值：所有时间步距离都是offset
    expected_ade = offset
    expected_fde = offset
    
    print(f"\n理论值:")
    print(f"  ADE: {expected_ade:.6f}")
    print(f"  FDE: {expected_fde:.6f}")
    
    assert abs(metrics['ADE'] - expected_ade) < 1e-5, \
        f"ADE应该为{expected_ade}，但得到 {metrics['ADE']}"
    assert abs(metrics['FDE'] - expected_fde) < 1e-5, \
        f"FDE应该为{expected_fde}，但得到 {metrics['FDE']}"
    print("✅ 测试通过: 恒定偏移计算正确")
    print()


def test_miss_rate():
    """测试4: Miss Rate 计算"""
    print("=" * 60)
    print("测试4: Miss Rate 计算")
    print("=" * 60)
    
    B, T = 4, 80
    miss_threshold = 2.0
    
    # 创建4个样本
    predictions = torch.zeros(B, T, 4)
    targets = torch.zeros(B, T, 4)
    
    # 样本0: 距离始终为1米（< threshold）→ 不miss
    predictions[0, :, 0] = 1.0
    targets[0, :, 0] = 0.0
    
    # 样本1: 距离始终为3米（> threshold）→ miss
    predictions[1, :, 0] = 3.0
    targets[1, :, 0] = 0.0
    
    # 样本2: 距离始终为1.5米（< threshold）→ 不miss
    predictions[2, :, 0] = 1.5
    targets[2, :, 0] = 0.0
    
    # 样本3: 距离始终为5米（> threshold）→ miss
    predictions[3, :, 0] = 5.0
    targets[3, :, 0] = 0.0
    
    metrics = compute_metrics(predictions, targets, miss_threshold=miss_threshold)
    
    print(f"Miss Threshold: {miss_threshold} 米")
    print(f"样本0: 距离1.0米 → 不miss")
    print(f"样本1: 距离3.0米 → miss")
    print(f"样本2: 距离1.5米 → 不miss")
    print(f"样本3: 距离5.0米 → miss")
    print(f"\n评估结果:")
    print(f"  Miss Rate: {metrics['Miss_Rate']:.6f}")
    print(f"  ADE: {metrics['ADE']:.6f}")
    print(f"  FDE: {metrics['FDE']:.6f}")
    
    # 理论值：4个样本中2个miss，Miss Rate = 2/4 = 0.5
    expected_miss_rate = 0.5
    expected_ade = (1.0 + 3.0 + 1.5 + 5.0) / 4.0
    
    print(f"\n理论值:")
    print(f"  Miss Rate: {expected_miss_rate:.6f}")
    print(f"  ADE: {expected_ade:.6f}")
    
    assert abs(metrics['Miss_Rate'] - expected_miss_rate) < 1e-5, \
        f"Miss Rate应该为{expected_miss_rate}，但得到 {metrics['Miss_Rate']}"
    assert abs(metrics['ADE'] - expected_ade) < 1e-5, \
        f"ADE应该为{expected_ade}，但得到 {metrics['ADE']}"
    print("✅ 测试通过: Miss Rate计算正确")
    print()


def test_batch_processing():
    """测试5: 批量处理"""
    print("=" * 60)
    print("测试5: 批量处理")
    print("=" * 60)
    
    B, T = 10, 80
    
    # 创建批量数据：每个样本有不同的偏移
    predictions = torch.zeros(B, T, 4)
    targets = torch.zeros(B, T, 4)
    
    for b in range(B):
        offset = (b + 1) * 1.0  # 每个样本偏移不同
        predictions[b, :, 0] = offset
        targets[b, :, 0] = 0.0
    
    metrics = compute_metrics(predictions, targets, miss_threshold=2.0)
    
    print(f"批量大小: {B}")
    print(f"每个样本的偏移: 1, 2, 3, ..., {B} 米")
    print(f"\n评估结果:")
    print(f"  ADE: {metrics['ADE']:.6f}")
    print(f"  FDE: {metrics['FDE']:.6f}")
    
    # 理论值：平均偏移 = (1+2+...+10)/10 = 5.5
    expected_ade = np.mean([i+1 for i in range(B)])
    
    print(f"\n理论值:")
    print(f"  ADE: {expected_ade:.6f}")
    
    assert abs(metrics['ADE'] - expected_ade) < 1e-5, \
        f"ADE应该为{expected_ade}，但得到 {metrics['ADE']}"
    print("✅ 测试通过: 批量处理正确")
    print()


def test_coordinate_system():
    """测试6: 坐标系统（验证只使用x,y，忽略cos,sin）"""
    print("=" * 60)
    print("测试6: 坐标系统验证")
    print("=" * 60)
    
    B, T = 1, 80
    
    # 创建轨迹：x,y相同，但cos,sin不同
    predictions = torch.zeros(B, T, 4)
    predictions[0, :, 0] = 1.0  # x
    predictions[0, :, 1] = 0.0  # y
    predictions[0, :, 2] = 1.0   # cos
    predictions[0, :, 3] = 0.0  # sin
    
    targets = torch.zeros(B, T, 4)
    targets[0, :, 0] = 1.0   # x相同
    targets[0, :, 1] = 0.0   # y相同
    targets[0, :, 2] = 0.0   # cos不同
    targets[0, :, 3] = 1.0   # sin不同
    
    metrics = compute_metrics(predictions, targets, miss_threshold=2.0)
    
    print(f"预测轨迹: (1, 0), cos=1, sin=0")
    print(f"目标轨迹: (1, 0), cos=0, sin=1")
    print(f"说明: x,y相同，但heading不同")
    print(f"\n评估结果:")
    print(f"  ADE: {metrics['ADE']:.6f}")
    print(f"  FDE: {metrics['FDE']:.6f}")
    
    # 理论值：只计算x,y距离，应该为0
    expected_ade = 0.0
    expected_fde = 0.0
    
    print(f"\n理论值:")
    print(f"  ADE: {expected_ade:.6f}")
    print(f"  FDE: {expected_fde:.6f}")
    
    assert abs(metrics['ADE'] - expected_ade) < 1e-5, \
        f"ADE应该为{expected_ade}（只计算x,y），但得到 {metrics['ADE']}"
    assert abs(metrics['FDE'] - expected_fde) < 1e-5, \
        f"FDE应该为{expected_fde}（只计算x,y），但得到 {metrics['FDE']}"
    print("✅ 测试通过: 只使用x,y坐标计算距离（忽略heading）")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("评估指标计算正确性测试")
    print("=" * 60 + "\n")
    
    try:
        test_identical_trajectories()
        test_known_distance()
        test_constant_offset()
        test_miss_rate()
        test_batch_processing()
        test_coordinate_system()
        
        print("=" * 60)
        print("✅ 所有测试通过！评估代码计算正确。")
        print("=" * 60)
        
    except AssertionError as e:
        print("=" * 60)
        print(f"❌ 测试失败: {e}")
        print("=" * 60)
        raise
    except Exception as e:
        print("=" * 60)
        print(f"❌ 测试出错: {e}")
        print("=" * 60)
        raise

