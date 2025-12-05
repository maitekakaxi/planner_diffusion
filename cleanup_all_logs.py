#!/usr/bin/env python3
"""
清理所有训练日志文件
"""
import os
import shutil
from pathlib import Path

def cleanup_all():
    base_dir = Path("/mnt/workspace/Diffusion-Planner/training_log")
    total_freed = 0
    
    print("=" * 60)
    print("清理训练日志文件")
    print("=" * 60)
    print()
    
    # 1. 删除所有.log和.pid文件
    print("1. 删除日志和PID文件...")
    for pattern in ["*.log", "*.pid"]:
        for file in base_dir.glob(pattern):
            try:
                size = file.stat().st_size
                file.unlink()
                total_freed += size
                print(f"  ✓ 已删除: {file.name} ({size/1024/1024:.2f} MB)")
            except Exception as e:
                print(f"  ✗ 删除失败: {file.name} - {e}")
    print()
    
    # 2. 删除所有wandb目录
    print("2. 删除wandb目录...")
    for root, dirs, files in os.walk(base_dir):
        if 'wandb' in dirs:
            wandb_path = Path(root) / 'wandb'
            try:
                size = sum(f.stat().st_size for f in wandb_path.rglob('*') if f.is_file())
                shutil.rmtree(wandb_path)
                total_freed += size
                print(f"  ✓ 已删除: {wandb_path} ({size/1024/1024:.2f} MB)")
            except Exception as e:
                print(f"  ✗ 删除失败: {wandb_path} - {e}")
    print()
    
    # 3. 删除所有tb目录
    print("3. 删除TensorBoard目录...")
    for root, dirs, files in os.walk(base_dir):
        if 'tb' in dirs:
            tb_path = Path(root) / 'tb'
            try:
                size = sum(f.stat().st_size for f in tb_path.rglob('*') if f.is_file())
                shutil.rmtree(tb_path)
                total_freed += size
                print(f"  ✓ 已删除: {tb_path} ({size/1024/1024:.2f} MB)")
            except Exception as e:
                print(f"  ✗ 删除失败: {tb_path} - {e}")
    print()
    
    # 4. 删除offline-run目录
    print("4. 删除offline-run目录...")
    for root, dirs, files in os.walk(base_dir):
        for dirname in dirs:
            if dirname.startswith('offline-run-'):
                offline_path = Path(root) / dirname
                try:
                    size = sum(f.stat().st_size for f in offline_path.rglob('*') if f.is_file())
                    shutil.rmtree(offline_path)
                    total_freed += size
                    print(f"  ✓ 已删除: {offline_path} ({size/1024/1024:.2f} MB)")
                except Exception as e:
                    print(f"  ✗ 删除失败: {offline_path} - {e}")
    print()
    
    print("=" * 60)
    print(f"清理完成！共释放空间: {total_freed/1024/1024:.2f} MB ({total_freed/1024/1024/1024:.2f} GB)")
    print("=" * 60)

if __name__ == "__main__":
    cleanup_all()

