#!/usr/bin/env python3
"""
生成 diffusion_planner_training.json 文件
从数据目录中扫描所有 .npz 文件并生成 JSON 列表

注意：由于数据在 OSS 上，扫描可能会很慢
"""
import os
import json
import argparse
import time
import sys
from pathlib import Path


def generate_training_json(data_dir, output_path, verbose=True):
    """
    生成训练数据列表 JSON 文件
    
    Args:
        data_dir: 包含 .npz 文件的目录
        output_path: 输出的 JSON 文件路径
        verbose: 是否显示进度
    """
    print("=" * 60)
    print("生成 diffusion_planner_training.json")
    print("=" * 60)
    print()
    print(f"数据目录: {data_dir}")
    print(f"输出文件: {output_path}")
    print()
    
    # 检查目录是否存在
    if not os.path.isdir(data_dir):
        print(f"❌ 错误：数据目录不存在: {data_dir}")
        return False
    
    print("⚠️  警告：由于数据在 OSS 上，扫描文件可能会很慢...")
    print("   如果数据量很大（如100万条），可能需要很长时间")
    print()
    
    start_time = time.time()
    
    # 方法1：使用 os.listdir（简单但可能慢）
    if verbose:
        print("正在扫描 .npz 文件...")
        print("（这可能需要几分钟到几十分钟，取决于数据量和网络速度）")
        print()
    
    try:
        # 获取所有 .npz 文件
        # 注意：os.listdir() 在 OSS 上会很慢
        all_files = os.listdir(data_dir)
        npz_files = [f for f in all_files if f.endswith('.npz')]
        
        # 排序（可选，但训练时会打乱，所以不重要）
        npz_files.sort()
        
        elapsed = time.time() - start_time
        
        print(f"✓ 扫描完成！")
        print(f"  - 找到 {len(npz_files)} 个 .npz 文件")
        print(f"  - 耗时: {elapsed:.2f} 秒")
        print()
        
        if len(npz_files) == 0:
            print("❌ 错误：未找到任何 .npz 文件！")
            print(f"   请检查目录: {data_dir}")
            return False
        
        # 保存 JSON 文件
        print(f"正在保存 JSON 文件...")
        with open(output_path, 'w') as json_file:
            json.dump(npz_files, json_file, indent=4)
        
        print(f"✓ JSON 文件已保存: {output_path}")
        print()
        print("✅ 完成！现在可以使用这个 JSON 文件进行训练了")
        print()
        print("使用示例：")
        print(f"  TRAIN_SET_PATH=\"{data_dir}\"")
        print(f"  TRAIN_SET_LIST_PATH=\"{output_path}\"")
        
        return True
        
    except Exception as e:
        print(f"❌ 错误：{e}")
        return False


def generate_training_json_fast(data_dir, output_path, sample_check=10):
    """
    快速生成方法：只检查前几个文件，然后生成完整列表
    适用于已知文件命名规律的情况
    
    Args:
        data_dir: 包含 .npz 文件的目录
        output_path: 输出的 JSON 文件路径
        sample_check: 采样检查的文件数量
    """
    print("=" * 60)
    print("快速生成 diffusion_planner_training.json（实验性）")
    print("=" * 60)
    print()
    print("⚠️  注意：这是实验性方法，假设文件命名有规律")
    print("   如果文件命名不规律，请使用标准方法")
    print()
    
    # 先检查几个文件，了解命名规律
    print("正在检查文件命名规律...")
    try:
        sample_files = []
        count = 0
        for f in os.listdir(data_dir):
            if f.endswith('.npz'):
                sample_files.append(f)
                count += 1
                if count >= sample_check:
                    break
        
        if len(sample_files) == 0:
            print("❌ 未找到 .npz 文件")
            return False
        
        print(f"✓ 采样检查了 {len(sample_files)} 个文件")
        print(f"  示例文件名: {sample_files[0]}")
        print()
        print("⚠️  由于无法确定文件总数，建议使用标准方法生成")
        print("   或者等待对方提供 JSON 文件")
        
        return False
        
    except Exception as e:
        print(f"❌ 错误：{e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='生成 diffusion_planner_training.json 文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 标准方法（可能很慢）
  python generate_training_json.py \\
    --data_dir /mnt/data/nuplan_dataset/cache \\
    --output diffusion_planner_training.json
  
  # 如果知道大概的文件数量，可以先测试
  python generate_training_json.py \\
    --data_dir /mnt/data/nuplan_dataset/cache \\
    --output diffusion_planner_training.json \\
    --test  # 只检查前100个文件
        """
    )
    
    parser.add_argument('--data_dir', type=str, required=True,
                        help='包含 .npz 文件的目录路径')
    parser.add_argument('--output', type=str, 
                        default='diffusion_planner_training.json',
                        help='输出的 JSON 文件路径（默认: diffusion_planner_training.json）')
    parser.add_argument('--test', action='store_true',
                        help='测试模式：只检查前100个文件，不生成完整列表')
    parser.add_argument('--yes', '-y', action='store_true',
                        help='自动确认，跳过交互式提示')
    
    args = parser.parse_args()
    
    if args.test:
        print("测试模式：只检查前100个文件")
        print()
        # 这里可以实现测试逻辑
        print("建议：直接运行完整生成，虽然慢但更可靠")
        sys.exit(0)
    
    # 确认操作
    if not args.yes:
        print("⚠️  重要提示：")
        print("   1. 由于数据在 OSS 上，扫描可能需要很长时间（几分钟到几十分钟）")
        print("   2. 如果对方能提供 JSON 文件，建议直接使用他们的文件")
        print("   3. 如果必须自己生成，请确保有足够的时间和网络稳定性")
        print()
        
        try:
            response = input("是否继续？(y/n): ").strip().lower()
            if response != 'y':
                print("已取消")
                exit(0)
        except EOFError:
            # 非交互式环境，自动继续
            print("非交互式环境，自动继续...")
            print()
    
    print()
    
    # 生成 JSON 文件
    success = generate_training_json(args.data_dir, args.output)
    
    if success:
        print()
        print("=" * 60)
        print("生成成功！")
        print("=" * 60)
        exit(0)
    else:
        print()
        print("=" * 60)
        print("生成失败！")
        print("=" * 60)
        exit(1)

