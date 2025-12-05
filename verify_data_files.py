#!/usr/bin/env python3
"""
验证数据文件匹配性
不遍历整个数据集，只做快速检查
"""
import os
import json
import sys
import argparse
from pathlib import Path


def verify_data_files(data_dir, json_path, sample_size=100):
    """
    验证 JSON 文件和数据文件的匹配性
    
    Args:
        data_dir: npz 文件所在目录
        json_path: diffusion_planner_training.json 文件路径
        sample_size: 采样检查的文件数量（避免遍历全部文件）
    """
    print("=" * 60)
    print("数据文件验证工具")
    print("=" * 60)
    print()
    
    # 1. 检查 JSON 文件是否存在
    if not os.path.exists(json_path):
        print(f"❌ JSON 文件不存在: {json_path}")
        return False
    
    print(f"✓ JSON 文件存在: {json_path}")
    
    # 2. 读取 JSON 文件
    try:
        with open(json_path, 'r') as f:
            file_list = json.load(f)
        print(f"✓ JSON 文件格式正确，包含 {len(file_list)} 个文件名")
    except Exception as e:
        print(f"❌ JSON 文件读取失败: {e}")
        return False
    
    # 3. 检查数据目录是否存在
    if not os.path.isdir(data_dir):
        print(f"❌ 数据目录不存在: {data_dir}")
        return False
    
    print(f"✓ 数据目录存在: {data_dir}")
    print()
    
    # 4. 采样检查文件是否存在（不遍历全部）
    print(f"正在采样检查 {min(sample_size, len(file_list))} 个文件...")
    print()
    
    import random
    sample_indices = random.sample(range(len(file_list)), min(sample_size, len(file_list)))
    
    missing_files = []
    existing_files = []
    
    for idx in sample_indices:
        filename = file_list[idx]
        filepath = os.path.join(data_dir, filename)
        
        if os.path.exists(filepath):
            existing_files.append(filename)
        else:
            missing_files.append(filename)
    
    # 5. 报告结果
    print("=" * 60)
    print("验证结果")
    print("=" * 60)
    print(f"采样检查文件数: {len(sample_indices)}")
    print(f"✓ 存在的文件: {len(existing_files)}")
    
    if missing_files:
        print(f"❌ 缺失的文件: {len(missing_files)}")
        print("\n缺失的文件示例（前10个）:")
        for f in missing_files[:10]:
            print(f"  - {f}")
        if len(missing_files) > 10:
            print(f"  ... 还有 {len(missing_files) - 10} 个缺失文件")
        print()
        print("⚠️  警告：JSON 文件中列出的文件在数据目录中不存在！")
        print("   训练时可能会报 FileNotFoundError")
        return False
    else:
        print("✓ 所有采样检查的文件都存在")
        print()
        print("✅ 数据文件验证通过！")
        print()
        print("注意：")
        print("  - 这只是采样检查，不是全部文件")
        print("  - 如果采样检查通过，大概率所有文件都存在")
        print("  - 文件顺序不影响训练（训练时会随机打乱）")
        return True


def quick_check_json_format(json_path):
    """快速检查 JSON 文件格式"""
    try:
        with open(json_path, 'r') as f:
            file_list = json.load(f)
        
        if not isinstance(file_list, list):
            print(f"❌ JSON 文件格式错误：应该是数组，但得到 {type(file_list)}")
            return False
        
        if len(file_list) == 0:
            print("⚠️  JSON 文件为空")
            return False
        
        # 检查第一个元素是否是字符串（文件名）
        if not isinstance(file_list[0], str):
            print(f"❌ JSON 文件格式错误：数组元素应该是字符串（文件名）")
            return False
        
        print(f"✓ JSON 文件格式正确")
        print(f"  - 类型：数组")
        print(f"  - 长度：{len(file_list)}")
        print(f"  - 示例文件名：{file_list[0]}")
        return True
        
    except json.JSONDecodeError as e:
        print(f"❌ JSON 文件解析失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 读取 JSON 文件失败: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='验证数据文件匹配性')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='npz 文件所在目录')
    parser.add_argument('--json_path', type=str, required=True,
                        help='diffusion_planner_training.json 文件路径')
    parser.add_argument('--sample_size', type=int, default=100,
                        help='采样检查的文件数量（默认100，避免遍历全部）')
    parser.add_argument('--quick', action='store_true',
                        help='只快速检查 JSON 格式，不检查文件是否存在')
    
    args = parser.parse_args()
    
    if args.quick:
        # 快速模式：只检查 JSON 格式
        print("快速模式：只检查 JSON 文件格式")
        print()
        success = quick_check_json_format(args.json_path)
        sys.exit(0 if success else 1)
    else:
        # 完整模式：检查文件匹配
        success = verify_data_files(args.data_dir, args.json_path, args.sample_size)
        sys.exit(0 if success else 1)

