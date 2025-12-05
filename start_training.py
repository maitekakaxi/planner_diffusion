#!/usr/bin/env python3
"""
启动后台训练任务
"""
import os
import subprocess
import time
from pathlib import Path

def start_training():
    """启动后台训练"""
    print("=" * 60)
    print("启动后台训练任务")
    print("=" * 60)
    print()
    
    # 1. 停止旧进程
    print("1. 检查并停止旧训练进程...")
    try:
        subprocess.run(["pkill", "-f", "train_predictor.py"], 
                      stdout=subprocess.DEVNULL, 
                      stderr=subprocess.DEVNULL)
        time.sleep(2)
        print("✓ 已停止旧进程（如果有）")
    except:
        print("✓ 没有运行中的训练进程")
    print()
    
    # 2. 设置环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    
    # 3. 准备命令
    python_path = "/root/miniconda3/envs/diffusion_planner/bin/python"
    train_set_path = "/mnt/workspace/dataset/diffusion_planner_cache0/"
    train_set_list = "/mnt/workspace/Diffusion-Planner/diffusion_planner_training_local.json"
    work_dir = "/mnt/workspace/Diffusion-Planner"
    
    cmd = [
        "sudo", "-E",
        python_path, "-m", "torch.distributed.run",
        "--nnodes", "1",
        "--nproc-per-node", "2",
        "--standalone",
        "train_predictor.py",
        "--train_set", train_set_path,
        "--train_set_list", train_set_list,
        "--num_workers", "2",
        "--no-pin-mem",
        "--train_epochs", "1000000",
        "--use_wandb", "False",
        "--save_utd", "2000000"
    ]
    
    print("2. 启动训练进程...")
    print(f"   工作目录: {work_dir}")
    print(f"   训练数据: {train_set_path}")
    print(f"   Epochs: 1000000")
    print(f"   保存频率: 每 2000000 个 epoch（不会保存）")
    print(f"   日志: 输出到 /dev/null（不写入磁盘）")
    print()
    
    # 4. 启动后台进程
    try:
        process = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )
        
        print(f"✓ 训练进程已启动！")
        print(f"   进程ID: {process.pid}")
        print()
        
        # 5. 保存PID
        pid_file = Path(work_dir) / "training_log" / f"training_{int(time.time())}.pid"
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(process.pid))
        print(f"   PID文件: {pid_file}")
        print()
        
        # 6. 等待几秒后检查进程
        print("3. 验证训练进程...")
        time.sleep(3)
        
        # 检查进程是否还在运行
        try:
            os.kill(process.pid, 0)  # 检查进程是否存在
            print(f"✓ 训练进程正在运行 (PID: {process.pid})")
        except OSError:
            print("✗ 训练进程已退出，可能启动失败")
            return False
        
        # 检查是否有train_predictor进程
        result = subprocess.run(
            ["pgrep", "-f", "train_predictor.py"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            pids = result.stdout.strip().split('\n')
            print(f"✓ 找到 {len(pids)} 个训练相关进程")
            for pid in pids[:3]:
                print(f"   - PID: {pid}")
        else:
            print("⚠ 未找到训练进程，可能还在启动中...")
        
        print()
        print("=" * 60)
        print("训练已成功启动！")
        print("=" * 60)
        print()
        print("训练配置：")
        print("  - 不会保存权重文件")
        print("  - 不会写入日志文件")
        print("  - wandb 已禁用")
        print()
        print("查看进程: ps aux | grep train_predictor | grep -v grep")
        print("停止训练: pkill -f train_predictor.py")
        
        return True
        
    except Exception as e:
        print(f"✗ 启动失败: {e}")
        return False

if __name__ == "__main__":
    start_training()

