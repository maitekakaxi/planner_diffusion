import torch
import torch.nn as nn
import time
import argparse
import threading
import numpy as np
from typing import List, Dict

class H200MultiGPUOccupier:
    def __init__(self):
        self.running = False
        self.threads = []
        self.memory_tensors = {}
        
    def get_gpu_memory_info(self, device_id: int) -> Dict:
        """获取GPU内存信息"""
        try:
            torch.cuda.set_device(device_id)
            total_memory = torch.cuda.get_device_properties(device_id).total_memory
            allocated_memory = torch.cuda.memory_allocated(device_id)
            free_memory = total_memory - allocated_memory
            return {
                'total_gb': total_memory / (1024**3),
                'allocated_gb': allocated_memory / (1024**3),
                'free_gb': free_memory / (1024**3),
                'name': torch.cuda.get_device_name(device_id)
            }
        except Exception as e:
            print(f"获取GPU {device_id} 信息失败: {e}")
            return {'total_gb': 0, 'allocated_gb': 0, 'free_gb': 0, 'name': 'Unknown'}
    
    def occupy_single_gpu(self, device_id: int, memory_utilization: float = 0.7):
        """单个GPU的完整占用任务"""
        try:
            # 设置当前线程使用的GPU
            torch.cuda.set_device(device_id)
            device = torch.device(f'cuda:{device_id}')
            
            memory_info = self.get_gpu_memory_info(device_id)
            print(f"=== 开始占用 GPU {device_id}: {memory_info['name']} ===")
            print(f"    总显存: {memory_info['total_gb']:.1f}GB")
            print(f"    目标利用率: {memory_utilization*100:.1f}%")
            
            # 为计算任务预留空间
            reserved_for_computation = 0.2
            actual_utilization = min(memory_utilization, 1.0 - reserved_for_computation)
            target_memory_gb = memory_info['total_gb'] * actual_utilization
            
            # 分配显存占用
            print(f"GPU {device_id}: 分配显存占用")
            memory_tensors = self._allocate_memory_batch(device_id, target_memory_gb)
            self.memory_tensors[device_id] = memory_tensors
            
            # 启动计算任务
            print(f"GPU {device_id}: 启动计算任务")
            self._high_intensity_computation_worker(device_id)
            
        except Exception as e:
            print(f"GPU {device_id}: 错误 - {e}")
    
    def _allocate_memory_batch(self, device_id: int, target_gb: float) -> List[torch.Tensor]:
        """批量分配显存占用"""
        device = torch.device(f'cuda:{device_id}')
        tensors = []
        allocated_gb = 0
        
        # 使用不同大小的块来分配
        chunk_sizes = [2.0, 1.0, 0.5]
        
        for chunk_gb in chunk_sizes:
            while allocated_gb < target_gb and self.running:
                try:
                    current_chunk = min(chunk_gb, target_gb - allocated_gb)
                    if current_chunk < 0.1:
                        break
                        
                    elements = int(current_chunk * (1024**3) / 4)
                    side_len = int(np.sqrt(elements))
                    
                    # 创建随机张量
                    tensor = torch.randn(side_len, side_len, device=device, dtype=torch.float32)
                    tensors.append(tensor)
                    
                    allocated_gb = torch.cuda.memory_allocated(device_id) / (1024**3)
                    print(f"GPU {device_id}: 显存占用 {allocated_gb:.1f}GB / {target_gb:.1f}GB")
                    
                    time.sleep(0.1)
                    
                except torch.cuda.OutOfMemoryError:
                    print(f"GPU {device_id}: 显存分配OOM")
                    break
                except Exception as e:
                    print(f"GPU {device_id}: 显存分配错误 - {e}")
                    break
        
        print(f"GPU {device_id}: 显存分配完成")
        return tensors
    
    def _high_intensity_computation_worker(self, device_id: int):
        """高强度计算工作线程"""
        try:
            torch.cuda.set_device(device_id)
            device = torch.device(f'cuda:{device_id}')
            
            print(f"GPU {device_id}: 高强度计算 worker 启动")
            
            iteration = 0
            while self.running:
                try:
                    # 检查可用显存，使用更大的矩阵
                    memory_info = self.get_gpu_memory_info(device_id)
                    available_gb = memory_info['free_gb']
                    
                    # 增加矩阵大小，提高计算强度
                    if available_gb > 10:
                        size1, size2, size3 = 6000, 5000, 4000
                    elif available_gb > 5:
                        size1, size2, size3 = 4000, 3000, 2000
                    elif available_gb > 2:
                        size1, size2, size3 = 3000, 2000, 1000
                    else:
                        size1, size2, size3 = 2000, 1500, 1000
                    
                    # 创建多个大矩阵
                    A = torch.randn(size1, size2, device=device)
                    B = torch.randn(size2, size3, device=device)
                    C = torch.randn(size3, size1, device=device)
                    
                    # 高强度计算 - 多个矩阵乘法链
                    start_time = time.time()
                    
                    # 链式矩阵乘法，增加计算复杂度
                    AB = torch.mm(A, B)           # (size1, size2) * (size2, size3) = (size1, size3)
                    BC = torch.mm(B, C)           # (size2, size3) * (size3, size1) = (size2, size1)
                    CA = torch.mm(C, A)           # (size3, size1) * (size1, size2) = (size3, size2)
                    
                    # 更多计算操作
                    ABC = torch.mm(AB, C)         # (size1, size3) * (size3, size1) = (size1, size1)
                    BCA = torch.mm(BC, A)         # (size2, size1) * (size1, size2) = (size2, size2)
                    CAB = torch.mm(CA, B)         # (size3, size2) * (size2, size3) = (size3, size3)
                    
                    # 最终计算和求和
                    result1 = ABC.sum()
                    result2 = BCA.sum() 
                    result3 = CAB.sum()
                    
                    final_result = result1 + result2 + result3
                    
                    compute_time = time.time() - start_time
                    
                    iteration += 1
                    if iteration % 10 == 0:  # 更频繁地输出日志
                        memory_used = torch.cuda.memory_allocated(device_id) / (1024**3)
                        gflops = (2.0 * size1 * size2 * size3 * 6) / (compute_time * 1e9)  # 估算GFLOPS
                        print(f"GPU {device_id}: Iter {iteration}, "
                              f"Size: ({size1},{size2},{size3}), "
                              f"Time: {compute_time*1000:.1f}ms, "
                              f"GFLOPS: {gflops:.1f}, "
                              f"Memory: {memory_used:.1f}GB")
                    
                    # 减少休息时间，增加计算频率
                    del A, B, C, AB, BC, CA, ABC, BCA, CAB
                    torch.cuda.empty_cache()
                    
                    # 更短的休息时间，从0.5秒减少到0.1秒
                    time.sleep(0.1)
                    
                except torch.cuda.OutOfMemoryError:
                    print(f"GPU {device_id}: 计算OOM，等待后重试")
                    time.sleep(1)
                except Exception as e:
                    print(f"GPU {device_id}: 计算错误 - {e}")
                    torch.cuda.empty_cache()
                    time.sleep(1)
                    
        except Exception as e:
            print(f"GPU {device_id}: 计算worker初始化错误 - {e}")
    
    def _additional_computation_worker(self, device_id: int):
        """额外的计算任务，进一步增加计算强度"""
        try:
            torch.cuda.set_device(device_id)
            device = torch.device(f'cuda:{device_id}')
            
            print(f"GPU {device_id}: 额外计算 worker 启动")
            
            # 简单的神经网络模型用于额外计算
            class SimpleNet(nn.Module):
                def __init__(self, input_size, hidden_size, num_layers=4):
                    super().__init__()
                    layers = []
                    for i in range(num_layers):
                        layers.append(nn.Linear(input_size if i == 0 else hidden_size, hidden_size))
                        layers.append(nn.ReLU())
                    layers.append(nn.Linear(hidden_size, input_size))
                    self.net = nn.Sequential(*layers)
                
                def forward(self, x):
                    return self.net(x)
            
            iteration = 0
            while self.running:
                try:
                    # 根据可用显存调整网络大小
                    memory_info = self.get_gpu_memory_info(device_id)
                    available_gb = memory_info['free_gb']
                    
                    if available_gb > 3:
                        batch_size, input_size, hidden_size = 32, 2048, 2048
                    elif available_gb > 1.5:
                        batch_size, input_size, hidden_size = 16, 1024, 1024
                    else:
                        batch_size, input_size, hidden_size = 8, 512, 512
                    
                    model = SimpleNet(input_size, hidden_size).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                    
                    # 运行几个微迭代
                    for micro_iter in range(3):
                        if not self.running:
                            break
                            
                        x = torch.randn(batch_size, input_size, device=device)
                        target = torch.randn(batch_size, input_size, device=device)
                        
                        start_time = time.time()
                        output = model(x)
                        loss = nn.MSELoss()(output, target)
                        
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        
                        iteration += 1
                        
                        if iteration % 15 == 0:
                            memory_used = torch.cuda.memory_allocated(device_id) / (1024**3)
                            print(f"GPU {device_id}: NN Iter {iteration}, "
                                  f"Loss: {loss.item():.6f}, "
                                  f"Memory: {memory_used:.1f}GB")
                    
                    del model, x, target, output
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"GPU {device_id}: 额外计算错误 - {e}")
                    torch.cuda.empty_cache()
                    time.sleep(0.5)
                    
        except Exception as e:
            print(f"GPU {device_id}: 额外计算worker错误 - {e}")
    
    def start_occupation(self, gpu_ids: List[int], memory_utilization: float = 0.7, high_compute: bool = False):
        """开始多GPU占用"""
        if not torch.cuda.is_available():
            print("CUDA不可用！")
            return
            
        self.running = True
        available_gpus = torch.cuda.device_count()
        
        print(f"发现 {available_gpus} 个GPU")
        print(f"目标GPU: {gpu_ids}")
        print(f"显存利用率: {memory_utilization*100:.1f}%")
        print(f"高强度计算: {'是' if high_compute else '否'}")
        print("=" * 50)
        
        # 为每个GPU启动独立的占用线程
        for gpu_id in gpu_ids:
            if gpu_id >= available_gpus:
                print(f"GPU {gpu_id} 不存在，跳过")
                continue
                
            # 启动主计算任务
            gpu_thread = threading.Thread(
                target=self.occupy_single_gpu,
                args=(gpu_id, memory_utilization),
                daemon=True
            )
            gpu_thread.start()
            self.threads.append(gpu_thread)
            
            # 如果启用高强度计算，启动额外的计算任务
            if high_compute:
                extra_thread = threading.Thread(
                    target=self._additional_computation_worker,
                    args=(gpu_id,),
                    daemon=True
                )
                extra_thread.start()
                self.threads.append(extra_thread)
            
            # 错开启动时间
            time.sleep(1)
        
        print(f"已启动 {len(self.threads)} 个GPU占用线程")
        print("按 Ctrl+C 停止程序")
    
    def stop_occupation(self):
        """停止占用"""
        self.running = False
        print("正在停止所有占用线程...")
        
        # 等待线程结束
        for thread in self.threads:
            thread.join(timeout=3.0)
        
        # 清理显存
        for device_id in list(self.memory_tensors.keys()):
            if device_id in self.memory_tensors:
                del self.memory_tensors[device_id]
        
        torch.cuda.empty_cache()
        print("所有GPU占用已停止，显存已清理")

def main():
    parser = argparse.ArgumentParser(description='H200 多GPU占用程序 - 高强度版')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0], 
                       help='要占用的GPU ID列表 (默认: [0])')
    parser.add_argument('--memory-util', type=float, default=0.7,
                       help='显存利用率 (0.1-0.9, 默认: 0.7)')
    parser.add_argument('--high-compute', action='store_true',
                       help='启用高强度计算模式')
    
    args = parser.parse_args()
    
    # 参数验证
    args.memory_util = max(0.1, min(0.9, args.memory_util))
    
    occupier = H200MultiGPUOccupier()
    
    try:
        occupier.start_occupation(
            gpu_ids=args.gpus,
            memory_utilization=args.memory_util,
            high_compute=args.high_compute
        )
        
        # 主线程保持运行，定期显示状态
        while True:
            time.sleep(10)
            print("\n=== 当前GPU状态 ===")
            for gpu_id in args.gpus:
                try:
                    info = occupier.get_gpu_memory_info(gpu_id)
                    if info['total_gb'] > 0:
                        utilization = info['allocated_gb'] / info['total_gb'] * 100
                        print(f"GPU {gpu_id}: {utilization:5.1f}%占用 ({info['allocated_gb']:6.1f}GB / {info['total_gb']:6.1f}GB)")
                except:
                    print(f"GPU {gpu_id}: 状态获取失败")
            
    except KeyboardInterrupt:
        print("\n接收到中断信号...")
    finally:
        occupier.stop_occupation()

if __name__ == "__main__":
    main()