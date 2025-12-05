#!/usr/bin/env python3
"""
清理训练日志文件，释放磁盘空间
"""
import os
import shutil
from pathlib import Path

def get_size(path):
    """获取文件或目录大小（字节）"""
    if os.path.isfile(path):
        return os.path.getsize(path)
    elif os.path.isdir(path):
        total = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    total += os.path.getsize(filepath)
                except:
                    pass
        return total
    return 0

def format_size(size):
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"

def cleanup_training_logs():
    """清理训练日志"""
    base_dir = Path("/mnt/workspace/Diffusion-Planner/training_log")
    
    if not base_dir.exists():
        print(f"训练日志目录不存在: {base_dir}")
        return
    
    total_freed = 0
    
    print("=" * 60)
    print("开始清理训练日志文件")
    print("=" * 60)
    print()
    
    # 1. 清理训练日志文件 (*.log)
    print("1. 清理训练日志文件 (*.log)...")
    log_files = list(base_dir.glob("training_*.log"))
    for log_file in log_files:
        size = get_size(log_file)
        try:
            os.remove(log_file)
            total_freed += size
            print(f"  ✓ 已删除: {log_file.name} ({format_size(size)})")
        except Exception as e:
            print(f"  ✗ 删除失败: {log_file.name} - {e}")
    print()
    
    # 2. 清理PID文件
    print("2. 清理PID文件 (*.pid)...")
    pid_files = list(base_dir.glob("training_*.pid"))
    for pid_file in pid_files:
        try:
            os.remove(pid_file)
            print(f"  ✓ 已删除: {pid_file.name}")
        except Exception as e:
            print(f"  ✗ 删除失败: {pid_file.name} - {e}")
    print()
    
    # 3. 清理wandb目录
    print("3. 清理wandb数据目录...")
    wandb_dirs = []
    for root, dirs, files in os.walk(base_dir):
        if 'wandb' in dirs:
            wandb_path = os.path.join(root, 'wandb')
            wandb_dirs.append(wandb_path)
    
    for wandb_dir in wandb_dirs:
        size = get_size(wandb_dir)
        try:
            shutil.rmtree(wandb_dir)
            total_freed += size
            print(f"  ✓ 已删除: {wandb_dir} ({format_size(size)})")
        except Exception as e:
            print(f"  ✗ 删除失败: {wandb_dir} - {e}")
    print()
    
    # 4. 清理TensorBoard日志目录
    print("4. 清理TensorBoard日志目录...")
    tb_dirs = []
    for root, dirs, files in os.walk(base_dir):
        if 'tb' in dirs:
            tb_path = os.path.join(root, 'tb')
            tb_dirs.append(tb_path)
    
    for tb_dir in tb_dirs:
        size = get_size(tb_dir)
        try:
            shutil.rmtree(tb_dir)
            total_freed += size
            print(f"  ✓ 已删除: {tb_dir} ({format_size(size)})")
        except Exception as e:
            print(f"  ✗ 删除失败: {tb_dir} - {e}")
    print()
    
    # 5. 清理offline-run目录
    print("5. 清理wandb offline-run目录...")
    offline_dirs = []
    for root, dirs, files in os.walk(base_dir):
        for dirname in dirs:
            if dirname.startswith('offline-run-'):
                offline_path = os.path.join(root, dirname)
                offline_dirs.append(offline_path)
    
    for offline_dir in offline_dirs:
        size = get_size(offline_dir)
        try:
            shutil.rmtree(offline_dir)
            total_freed += size
            print(f"  ✓ 已删除: {offline_dir} ({format_size(size)})")
        except Exception as e:
            print(f"  ✗ 删除失败: {offline_dir} - {e}")
    print()
    
    # 6. 清理旧的评估结果文件（可选）
    print("6. 清理旧的评估结果文件...")
    eval_files = list(base_dir.rglob("evaluation_results_*.json"))
    for eval_file in eval_files:
        try:
            size = get_size(eval_file)
            os.remove(eval_file)
            total_freed += size
            print(f"  ✓ 已删除: {eval_file.name} ({format_size(size)})")
        except Exception as e:
            print(f"  ✗ 删除失败: {eval_file.name} - {e}")
    print()
    
    print("=" * 60)
    print(f"清理完成！共释放空间: {format_size(total_freed)}")
    print("=" * 60)

if __name__ == "__main__":
    cleanup_training_logs()

