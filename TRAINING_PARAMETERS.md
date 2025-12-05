# 训练参数配置说明

## 📍 参数定义位置

所有训练参数都在 `train_predictor.py` 文件的 `get_args()` 函数中定义（第31-100行）。

## 🔧 如何修改参数

有两种方式修改参数：

### 方式 1：在 `torch_run.sh` 中添加参数（推荐）

在训练命令后添加参数，例如：

```bash
sudo -E $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--num_workers 2 \
--no-pin-mem \
--batch_size 1024 \          # 修改 batch_size
--learning_rate 1e-4 \       # 修改学习率
--train_epochs 300           # 修改训练轮数
```

### 方式 2：直接修改 `train_predictor.py` 中的默认值

修改 `train_predictor.py` 中 `parser.add_argument()` 的 `default` 值。

---

## 📋 主要训练参数列表

### 🎯 核心训练参数

| 参数 | 默认值 | 说明 | 位置 |
|------|--------|------|------|
| `--batch_size` | 2048 | 批次大小（会分配到各GPU） | 第71行 |
| `--learning_rate` | 5e-4 | 学习率 | 第72行 |
| `--train_epochs` | 500 | 训练轮数 | 第69行 |
| `--save_utd` | 20 | 每N个epoch保存一次模型 | 第70行 |
| `--warm_up_epoch` | 5 | 预热轮数 | 第73行 |
| `--seed` | 3407 | 随机种子 | 第68行 |

### 📊 数据相关参数

| 参数 | 默认值 | 说明 | 位置 |
|------|--------|------|------|
| `--num_workers` | 4 | DataLoader工作进程数（已优化为2） | 第62行 |
| `--pin-mem` / `--no-pin-mem` | True | 是否固定内存（已优化为False） | 第63-65行 |
| `--augment_prob` | 0.5 | 数据增强概率 | 第59行 |
| `--use_data_augment` | True | 是否使用数据增强 | 第61行 |
| `--normalization_file_path` | 'normalization.json' | 归一化文件路径 | 第60行 |

### 🏗️ 模型结构参数

| 参数 | 默认值 | 说明 | 位置 |
|------|--------|------|------|
| `--encoder_depth` | 3 | 编码器层数 | 第84行 |
| `--decoder_depth` | 3 | 解码器层数 | 第85行 |
| `--num_heads` | 6 | 多头注意力头数 | 第86行 |
| `--hidden_dim` | 192 | 隐藏层维度 | 第87行 |
| `--diffusion_model_type` | 'x_start' | 扩散模型类型 | 第88行 |
| `--encoder_drop_path_rate` | 0.1 | 编码器dropout率 | 第74行 |
| `--decoder_drop_path_rate` | 0.1 | 解码器dropout率 | 第75行 |

### 📐 数据维度参数

| 参数 | 默认值 | 说明 | 位置 |
|------|--------|------|------|
| `--future_len` | 80 | 未来轨迹时间点数 | 第41行 |
| `--time_len` | 21 | 历史时间点数 | 第42行 |
| `--agent_num` | 32 | 代理（车辆）数量 | 第45行 |
| `--static_objects_num` | 5 | 静态物体数量 | 第48行 |
| `--lane_num` | 70 | 车道数量 | 第52行 |
| `--route_num` | 25 | 路径车道数量 | 第56行 |
| `--predicted_neighbor_num` | 10 | 预测的邻居车辆数 | 第91行 |

### 🔄 其他参数

| 参数 | 默认值 | 说明 | 位置 |
|------|--------|------|------|
| `--name` | 'diffusion-planner-training' | 训练日志名称 | 第34行 |
| `--save_dir` | '.' | 模型保存目录 | 第35行 |
| `--device` | 'cuda' | 运行设备 | 第79行 |
| `--use_ema` | True | 是否使用EMA | 第81行 |
| `--alpha_planning_loss` | 1.0 | 规划损失系数 | 第77行 |
| `--resume_model_path` | None | 恢复训练的模型路径 | 第92行 |
| `--use_wandb` | False | 是否使用wandb | 第94行 |

---

## 💡 常用参数调整建议

### 1. 调整 batch_size

**如果显存不足**：
```bash
--batch_size 1024  # 从 2048 减半
```

**如果显存充足，想加快训练**：
```bash
--batch_size 4096  # 增大 batch_size
```

**注意**：batch_size 会平均分配到各 GPU。例如 `--batch_size 2048` 在 2 个 GPU 上，每个 GPU 的 batch_size 是 1024。

### 2. 调整学习率

**如果训练不稳定**：
```bash
--learning_rate 1e-4  # 降低学习率
```

**如果想加快收敛**（需谨慎）：
```bash
--learning_rate 1e-3  # 提高学习率
```

### 3. 调整训练轮数

**快速测试**：
```bash
--train_epochs 10  # 只训练10轮
```

**完整训练**：
```bash
--train_epochs 500  # 默认值
```

### 4. 调整保存频率

**频繁保存（用于调试）**：
```bash
--save_utd 5  # 每5个epoch保存一次
```

**节省空间**：
```bash
--save_utd 50  # 每50个epoch保存一次
```

---

## 📝 完整配置示例

### 示例 1：快速测试配置

```bash
sudo -E $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--num_workers 2 \
--no-pin-mem \
--batch_size 512 \
--train_epochs 10 \
--save_utd 5
```

### 示例 2：显存优化配置

```bash
sudo -E $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--num_workers 2 \
--no-pin-mem \
--batch_size 1024 \
--encoder_drop_path_rate 0.0 \
--decoder_drop_path_rate 0.0
```

### 示例 3：完整训练配置（当前配置）

```bash
sudo -E $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--num_workers 2 \
--no-pin-mem
# 其他参数使用默认值
```

---

## 🔍 查看所有参数

运行以下命令查看所有可用参数：

```bash
cd /mnt/workspace/Diffusion-Planner
python train_predictor.py --help
```

---

## ⚠️ 注意事项

1. **batch_size 分配**：在分布式训练中，batch_size 会平均分配到各 GPU
2. **OSS 优化**：已设置 `num_workers=2` 和 `--no-pin-mem`，不建议修改
3. **数据维度参数**：通常不需要修改，除非数据格式改变
4. **模型结构参数**：修改会影响模型大小和性能

---

## 📍 参数定义文件位置

- **参数定义**：`/mnt/workspace/Diffusion-Planner/train_predictor.py` (第31-100行)
- **训练脚本**：`/mnt/workspace/Diffusion-Planner/torch_run.sh`
- **当前配置**：查看 `torch_run.sh` 中的参数

