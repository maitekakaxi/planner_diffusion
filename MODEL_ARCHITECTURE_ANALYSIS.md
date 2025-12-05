# Diffusion-Planner 模型架构与数据流程分析

## 📋 目录
1. [模型整体架构](#模型整体架构)
2. [数据输入输出流程](#数据输入输出流程)
3. [Loss 函数详解](#loss-函数详解)
4. [训练流程](#训练流程)
5. [推理流程](#推理流程)

---

## 🏗️ 模型整体架构

### 架构概览

```
输入数据 (Observation)
    ↓
Encoder (编码器)
    ├── AgentFusionEncoder (邻居车辆编码)
    ├── StaticFusionEncoder (静态物体编码)
    ├── LaneFusionEncoder (车道线编码)
    └── FusionEncoder (融合编码)
    ↓
Context Encoding (上下文编码) [B, N, D]
    ↓
Decoder (解码器 - Diffusion)
    ├── RouteEncoder (路径编码)
    └── DiT (Diffusion Transformer)
        ├── Timestep Embedding
        ├── Cross-Attention Blocks
        └── Final Layer
    ↓
输出轨迹 (Trajectory) [B, P, T, 4]
```

### 核心组件

#### 1. **Encoder (编码器)**
**位置**: `diffusion_planner/model/module/encoder.py`

**功能**: 将多模态输入编码为统一的上下文表示

**输入**:
- `neighbor_agents_past`: [B, P, T_past, 8] - 邻居车辆历史轨迹
- `static_objects`: [B, N_static, 10] - 静态物体
- `lanes`: [B, N_lane, T_lane, 12] - 车道线信息

**处理流程**:
1. **AgentFusionEncoder**: 编码邻居车辆
   - 使用 MixerBlock 处理时间序列
   - 输出: [B, P, D]
2. **StaticFusionEncoder**: 编码静态物体
   - 输出: [B, N_static, D]
3. **LaneFusionEncoder**: 编码车道线
   - 处理车道几何和速度限制
   - 输出: [B, N_lane, D]
4. **FusionEncoder**: 融合所有编码
   - Self-Attention 融合多模态信息
   - 输出: [B, N_total, D] (N_total = P + N_static + N_lane)

**输出**: `encoder_outputs['encoding']` - [B, N, D]

#### 2. **Decoder (解码器 - Diffusion)**
**位置**: `diffusion_planner/model/module/decoder.py`

**功能**: 基于上下文编码，通过扩散过程生成未来轨迹

**核心组件**:
- **RouteEncoder**: 编码路径信息
- **DiT (Diffusion Transformer)**: 扩散模型的核心
  - Timestep Embedding: 时间步嵌入
  - Cross-Attention: 与上下文编码交互
  - Final Layer: 输出预测

**训练模式**:
- 输入: `sampled_trajectories` + `diffusion_time`
- 输出: `score` - 预测的去噪结果

**推理模式**:
- 使用 DPM-Solver 进行采样
- 输出: `prediction` - 生成的轨迹

---

## 🔄 数据输入输出流程

### 训练阶段数据流

```
1. 数据加载 (Dataset)
   ↓
   .npz 文件 → 11个tensor
   ├── ego_current_state: [T_past, 11]
   ├── ego_agent_future: [T_future, 3]
   ├── neighbor_agents_past: [P, T_past, 8]
   ├── neighbor_agents_future: [P, T_future, 3]
   ├── lanes: [N_lane, T_lane, 12]
   ├── lanes_speed_limit: [N_lane]
   ├── lanes_has_speed_limit: [N_lane]
   ├── route_lanes: [N_route, T_lane, 12]
   ├── route_lanes_speed_limit: [N_route]
   ├── route_lanes_has_speed_limit: [N_route]
   └── static_objects: [N_static, 10]

2. 数据预处理 (train_epoch.py)
   ↓
   - 数据增强 (可选): StatePerturbation
   - Heading 转换: angle → (cos, sin)
   - 归一化: observation_normalizer

3. Loss 计算 (loss.py)
   ↓
   diffusion_loss_func():
   a) 准备真实轨迹
      - ego_future: [B, T, 4]
      - neighbors_future: [B, P, T, 4]
   
   b) 扩散过程
      - 随机采样时间步 t ~ U(ε, 1)
      - 添加噪声: x_T = mean + std * z
   
   c) 模型前向
      - Encoder → Context
      - Decoder → Score/Prediction
   
   d) 计算 Loss
      - ego_planning_loss: L2(score, gt)
      - neighbor_prediction_loss: L2(score, gt)
      - total_loss = neighbor_loss + α * ego_loss

4. 反向传播
   ↓
   - loss.backward()
   - grad_clip (max_norm=5)
   - optimizer.step()
   - EMA 更新
```

### 推理阶段数据流

```
1. 输入准备 (planner.py)
   ↓
   PlannerInput (nuPlan格式)
   → observation_adapter()
   → 转换为模型输入格式

2. 模型推理
   ↓
   a) Encoder 编码
      inputs → encoder_outputs['encoding']
   
   b) Decoder 采样
      - 初始化: x_T ~ N(0, I)
      - DPM-Solver 迭代去噪
      - 输出: prediction [B, P, T, 4]

3. 后处理
   ↓
   - 反归一化: state_normalizer.inverse()
   - 坐标转换: (cos, sin) → heading
   - 转换为 nuPlan Trajectory 格式
```

---

## 📊 Loss 函数详解

### Loss 函数位置
**文件**: `diffusion_planner/loss.py`

### Loss 计算流程

```python
def diffusion_loss_func(model, inputs, marginal_prob, futures, norm, loss, model_type):
    """
    计算扩散模型的损失
    
    参数:
        model: Diffusion_Planner 模型
        inputs: 模型输入字典
        marginal_prob: SDE 的边际概率函数
        futures: (ego_future, neighbors_future, mask)
        norm: StateNormalizer
        loss: 损失字典（用于累积）
        model_type: "score" 或 "x_start"
    """
    
    # 1. 准备真实轨迹
    ego_future, neighbors_future, neighbor_future_mask = futures
    # ego_future: [B, T, 4] (x, y, cos, sin)
    # neighbors_future: [B, P, T, 4]
    
    # 2. 获取当前状态
    ego_current = inputs["ego_current_state"][:, :4]  # [B, 4]
    neighbors_current = inputs["neighbor_agents_past"][:, :Pn, -1, :4]  # [B, P, 4]
    
    # 3. 合并当前状态和未来轨迹
    all_gt = torch.cat([current_states, norm(gt_future)], dim=2)  # [B, P, 1+T, 4]
    
    # 4. 扩散过程
    t = torch.rand(B) * (1 - eps) + eps  # 随机时间步 [B]
    z = torch.randn_like(gt_future)      # 噪声 [B, P, T, 4]
    
    mean, std = marginal_prob(all_gt[..., 1:, :], t)  # SDE 的边际分布
    xT = mean + std * z  # 加噪后的状态
    
    # 5. 模型前向
    merged_inputs = {
        **inputs,
        "sampled_trajectories": xT,
        "diffusion_time": t,
    }
    _, decoder_output = model(merged_inputs)
    score = decoder_output["score"]  # [B, P, T, 4]
    
    # 6. 计算损失
    if model_type == "score":
        # Score-based: 预测分数
        dpm_loss = torch.sum((score * std + z)**2, dim=-1)
    elif model_type == "x_start":
        # x_start-based: 直接预测去噪结果
        dpm_loss = torch.sum((score - all_gt[:, :, 1:, :])**2, dim=-1)
    
    # 7. 分离 ego 和 neighbor 损失
    loss["ego_planning_loss"] = dpm_loss[:, 0, :].mean()
    loss["neighbor_prediction_loss"] = dpm_loss[:, 1:, :][valid_mask].mean()
    
    return loss
```

### Loss 组成

**总损失**:
```python
total_loss = neighbor_prediction_loss + α * ego_planning_loss
```
其中 `α = alpha_planning_loss` (默认 1.0)

**两种模型类型**:

1. **Score-based** (`model_type="score"`):
   - 预测分数函数: `score = ∇_x log p_t(x)`
   - Loss: `||score * std + z||²`
   - 用于训练去噪分数

2. **x_start-based** (`model_type="x_start"`):
   - 直接预测去噪结果: `score = x_0`
   - Loss: `||score - x_0_gt||²`
   - 更直观，训练更稳定

**当前配置**: `diffusion_model_type = "x_start"`

---

## 🎯 训练流程

### 训练循环 (`train_predictor.py`)

```python
for epoch in range(train_epochs):
    # 1. 训练一个 epoch
    train_loss = train_epoch(train_loader, model, optimizer, args, ema, aug)
    
    # 2. 记录指标
    wandb_logger.log_metrics(train_loss, step=epoch+1)
    
    # 3. 保存模型 (每 save_utd 个 epoch)
    if (epoch+1) % args.save_utd == 0:
        save_model(model, optimizer, scheduler, save_path, epoch, loss, wandb_id, ema)
    
    # 4. 更新学习率
    scheduler.step()
```

### 单个 Batch 的训练步骤 (`train_epoch.py`)

```python
for batch in data_loader:
    # 1. 数据准备
    inputs = prepare_inputs(batch)
    ego_future, neighbors_future = prepare_targets(batch)
    
    # 2. 数据增强 (可选)
    if aug:
        inputs, ego_future, neighbors_future = aug(...)
    
    # 3. Heading 转换
    ego_future = angle_to_cos_sin(ego_future)
    neighbors_future = angle_to_cos_sin(neighbors_future)
    
    # 4. 归一化
    inputs = observation_normalizer(inputs)
    
    # 5. 计算 Loss
    loss = diffusion_loss_func(model, inputs, ...)
    total_loss = loss['neighbor_prediction_loss'] + α * loss['ego_planning_loss']
    
    # 6. 反向传播
    total_loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5)
    optimizer.step()
    
    # 7. EMA 更新
    ema.update(model)
```

---

## 🔮 推理流程

### 推理步骤 (`planner.py`)

```python
def compute_planner_trajectory(planner_input):
    # 1. 转换输入格式
    inputs = planner_input_to_model_inputs(planner_input)
    
    # 2. 归一化
    inputs = observation_normalizer(inputs)
    
    # 3. 模型推理
    _, outputs = model(inputs)
    predictions = outputs['prediction']  # [B, P, T, 4]
    
    # 4. 后处理
    trajectory = outputs_to_trajectory(outputs, ego_state_history)
    
    return trajectory
```

### Decoder 推理模式 (`decoder.py`)

```python
if not self.training:
    # 推理模式: 使用 DPM-Solver 采样
    
    # 1. 初始化噪声
    x_T = torch.randn(B, P, T, 4)  # [B, P, T, 4]
    
    # 2. DPM-Solver 迭代去噪
    x_0 = dpm_sampler(
        model_fn=lambda x, t: self.dit(x, t, ...),
        x_T=x_T,
        ...
    )
    
    # 3. 反归一化
    prediction = state_normalizer.inverse(x_0)
    
    return {"prediction": prediction}
```

---

## 📈 关键参数说明

### 模型架构参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `hidden_dim` | 192 | Transformer 隐藏维度 |
| `num_heads` | 6 | 注意力头数 |
| `encoder_depth` | 3 | Encoder 层数 |
| `decoder_depth` | 3 | Decoder 层数 |
| `agent_num` | 32 | 邻居车辆数量 |
| `predicted_neighbor_num` | 10 | 需要预测的邻居数量 |
| `future_len` | 80 | 未来轨迹长度（时间步） |
| `time_len` | 21 | 历史轨迹长度 |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `batch_size` | 2048 | 批次大小 |
| `learning_rate` | 0.0005 | 学习率 |
| `train_epochs` | 500 | 训练轮数 |
| `alpha_planning_loss` | 1.0 | Ego 损失权重 |
| `diffusion_model_type` | "x_start" | 模型类型 |
| `save_utd` | 20 | 每 N 个 epoch 保存一次 |

---

## 🔍 评估指标

### 常用指标

1. **ADE (Average Displacement Error)**
   - 平均位移误差
   - 所有时间步的平均 L2 距离

2. **FDE (Final Displacement Error)**
   - 最终位移误差
   - 最后一个时间步的 L2 距离

3. **Miss Rate**
   - 失败率
   - 如果任何时间步的距离 > 阈值，则认为是 miss

### 评估脚本

使用 `evaluate_model.py` 进行评估：

```bash
python evaluate_model.py \
    --checkpoint /path/to/model_epoch_100.pth \
    --args_file /path/to/args.json \
    --data_dir /mnt/dataset_processed \
    --data_list /path/to/diffusion_planner_training_local.json \
    --batch_size 32 \
    --use_ema \
    --output_file evaluation_results.json
```

---

## 📝 总结

1. **架构**: Encoder-Decoder 结构，使用 Diffusion 生成轨迹
2. **输入**: 多模态输入（车辆、车道、静态物体）
3. **输出**: 未来轨迹 (x, y, heading)
4. **Loss**: 扩散损失 + 加权 ego/neighbor 损失
5. **训练**: 标准扩散模型训练流程
6. **推理**: DPM-Solver 采样生成轨迹

