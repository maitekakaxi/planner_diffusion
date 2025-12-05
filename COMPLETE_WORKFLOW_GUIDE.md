# Diffusion-Planner 完整流程详解

## 📋 目录
1. [整体架构概览](#整体架构概览)
2. [训练流程详解](#训练流程详解)
3. [推理采样流程详解](#推理采样流程详解)
4. [数据流转详解](#数据流转详解)
5. [关键代码位置](#关键代码位置)

---

## 🏗️ 整体架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                    训练流程 (Training)                       │
├─────────────────────────────────────────────────────────────┤
│  入口: torch_run.sh / train_predictor.py                    │
│  ↓                                                           │
│  数据加载 → 模型前向 → Loss计算 → 反向传播 → 保存模型        │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                  推理流程 (Inference)                       │
├─────────────────────────────────────────────────────────────┤
│  入口: evaluate_model.py / planner.py                       │
│  ↓                                                           │
│  数据加载 → 模型前向 → 自动采样 → 生成轨迹 → 计算指标        │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 训练流程详解

### 1. 训练入口

**文件**: `torch_run.sh` 或 `train_predictor.py`

**执行命令**:
```bash
bash torch_run.sh
# 或
python train_predictor.py --train_set ... --train_set_list ...
```

**入口代码**: `train_predictor.py` 第 218-223 行

```python
if __name__ == "__main__":
    args = get_args()  # 解析命令行参数
    model_training(args)  # 开始训练
```

---

### 2. 训练初始化 (`train_predictor.py::model_training()`)

**位置**: `train_predictor.py` 第 111-216 行

**流程**:

```python
def model_training(args):
    # ========== 步骤 1: 分布式初始化 ==========
    global_rank, rank, _ = ddp.ddp_setup_universal(True, args)
    # 设置 DDP (Distributed Data Parallel)
    
    # ========== 步骤 2: 创建保存目录 ==========
    if global_rank == 0:
        save_path = f"{args.save_dir}/training_log/{args.name}/{time}/"
        os.makedirs(save_path, exist_ok=True)
        # 保存训练参数到 args.json
    
    # ========== 步骤 3: 数据加载器 ==========
    train_set = DiffusionPlannerData(
        args.train_set,           # 数据目录: /mnt/dataset_processed
        args.train_set_list,      # JSON文件: diffusion_planner_training_local.json
        args.agent_num,           # 32
        args.predicted_neighbor_num,  # 10
        args.future_len            # 80
    )
    
    train_sampler = DistributedSampler(train_set, ...)
    train_loader = DataLoader(
        train_set,
        sampler=train_sampler,
        batch_size=batch_size // world_size,  # 每个GPU的batch size
        num_workers=args.num_workers,
        pin_memory=args.pin_mem
    )
    
    # ========== 步骤 4: 创建模型 ==========
    diffusion_planner = Diffusion_Planner(args)
    diffusion_planner = diffusion_planner.to(device)
    
    if args.ddp:
        diffusion_planner = DDP(diffusion_planner, device_ids=[rank])
    
    # ========== 步骤 5: 优化器和调度器 ==========
    optimizer = optim.AdamW(params, lr=args.learning_rate)
    scheduler = CosineAnnealingWarmUpRestarts(optimizer, ...)
    
    # ========== 步骤 6: EMA (可选) ==========
    if args.use_ema:
        model_ema = ModelEma(diffusion_planner, decay=0.999)
    
    # ========== 步骤 7: 训练循环 ==========
    for epoch in range(init_epoch, train_epochs):
        train_loss = train_epoch(train_loader, model, optimizer, args, ema, aug)
        # 记录指标、保存模型等
```

---

### 3. 数据加载 (`dataset.py`)

**位置**: `diffusion_planner/utils/dataset.py`

**流程**:

```python
class DiffusionPlannerData(Dataset):
    def __init__(self, data_dir, data_list, ...):
        self.data_dir = data_dir  # /mnt/dataset_processed
        self.data_list = openjson(data_list)  # 读取JSON，得到文件列表
    
    def __getitem__(self, idx):
        # 加载 .npz 文件
        data = opendata(os.path.join(self.data_dir, self.data_list[idx]))
        
        # 返回 11 个 tensor:
        return (
            data['ego_current_state'],        # [T_past, 11]
            data['ego_agent_future'],         # [T_future, 3]
            data['neighbor_agents_past'],     # [P, T_past, 8]
            data['neighbor_agents_future'],  # [P, T_future, 3]
            data['lanes'],                    # [N_lane, T_lane, 12]
            data['lanes_speed_limit'],        # [N_lane]
            data['lanes_has_speed_limit'],    # [N_lane]
            data['route_lanes'],              # [N_route, T_lane, 12]
            data['route_lanes_speed_limit'],  # [N_route]
            data['route_lanes_has_speed_limit'], # [N_route]
            data['static_objects']            # [N_static, 10]
        )
```

**数据格式**:
- `.npz` 文件包含预处理好的数据
- 每个文件是一个场景的完整信息
- 返回 11 个 tensor 的元组

---

### 4. 训练一个 Epoch (`train_epoch.py`)

**位置**: `diffusion_planner/train_epoch.py` 第 11-130 行

**详细流程**:

```python
def train_epoch(data_loader, model, optimizer, args, ema, aug):
    model.train()  # 设置为训练模式
    
    for batch in data_loader:
        # ========== 步骤 1: 准备输入数据 ==========
        inputs = {
            'ego_current_state': batch[0].to(device),      # [B, T_past, 11]
            'neighbor_agents_past': batch[2].to(device),   # [B, P, T_past, 8]
            'lanes': batch[4].to(device),                  # [B, N_lane, T_lane, 12]
            'lanes_speed_limit': batch[5].to(device),      # [B, N_lane]
            'lanes_has_speed_limit': batch[6].to(device),  # [B, N_lane]
            'route_lanes': batch[7].to(device),            # [B, N_route, T_lane, 12]
            'route_lanes_speed_limit': batch[8].to(device), # [B, N_route]
            'route_lanes_has_speed_limit': batch[9].to(device), # [B, N_route]
            'static_objects': batch[10].to(device)         # [B, N_static, 10]
        }
        
        ego_future = batch[1].to(device)        # [B, T_future, 3] (x, y, heading)
        neighbors_future = batch[3].to(device)  # [B, P, T_future, 3]
        
        # ========== 步骤 2: 数据增强 (可选) ==========
        if aug is not None:
            inputs, ego_future, neighbors_future = aug(inputs, ego_future, neighbors_future)
        
        # ========== 步骤 3: Heading 转换 ==========
        # 将 heading (角度) 转换为 (cos, sin)
        ego_future = torch.cat([
            ego_future[..., :2],  # x, y
            torch.stack([
                ego_future[..., 2].cos(),
                ego_future[..., 2].sin()
            ], dim=-1)
        ], dim=-1)  # [B, T_future, 4] (x, y, cos, sin)
        
        # 同样处理 neighbors_future
        neighbors_future = torch.cat([...], dim=-1)  # [B, P, T_future, 4]
        
        # ========== 步骤 4: 归一化 ==========
        inputs = args.observation_normalizer(inputs)
        
        # ========== 步骤 5: 计算 Loss ==========
        optimizer.zero_grad()
        loss = {}
        
        loss, _ = diffusion_loss_func(
            model,
            inputs,
            model.sde.marginal_prob,  # SDE 的边际概率函数
            (ego_future, neighbors_future, mask),
            args.state_normalizer,
            loss,
            args.diffusion_model_type  # "x_start"
        )
        
        # ========== 步骤 6: 总损失 ==========
        loss['loss'] = loss['neighbor_prediction_loss'] + \
                      args.alpha_planning_loss * loss['ego_planning_loss']
        
        # ========== 步骤 7: 反向传播 ==========
        loss['loss'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)  # 梯度裁剪
        optimizer.step()
        
        # ========== 步骤 8: EMA 更新 ==========
        ema.update(model)
        
        # 记录损失
        epoch_loss.append(loss)
    
    return epoch_mean_loss, total_loss
```

---

### 5. Loss 计算 (`loss.py`)

**位置**: `diffusion_planner/loss.py` 第 8-70 行

**详细流程**:

```python
def diffusion_loss_func(model, inputs, marginal_prob, futures, norm, loss, model_type):
    # ========== 步骤 1: 准备真实轨迹 ==========
    ego_future, neighbors_future, neighbor_future_mask = futures
    # ego_future: [B, T, 4] (x, y, cos, sin)
    # neighbors_future: [B, P, T, 4]
    
    # 获取当前状态
    ego_current = inputs["ego_current_state"][:, :4]  # [B, 4]
    neighbors_current = inputs["neighbor_agents_past"][:, :Pn, -1, :4]  # [B, P, 4]
    
    # ========== 步骤 2: 合并当前状态和未来轨迹 ==========
    current_states = torch.cat([ego_current[:, None], neighbors_current], dim=1)  # [B, P, 4]
    gt_future = torch.cat([ego_future[:, None, :, :], neighbors_future], dim=1)  # [B, P, T, 4]
    
    all_gt = torch.cat([
        current_states[:, :, None, :],  # [B, P, 1, 4] 当前状态
        norm(gt_future)                  # [B, P, T, 4] 归一化的未来轨迹
    ], dim=2)  # [B, P, 1+T, 4]
    
    # ========== 步骤 3: 扩散过程 (加噪) ==========
    B = all_gt.shape[0]
    t = torch.rand(B, device=device) * (1 - eps) + eps  # [B] 随机时间步 t ~ U(ε, 1)
    z = torch.randn_like(gt_future)  # [B, P, T, 4] 噪声
    
    # 根据 SDE 计算加噪后的状态
    mean, std = marginal_prob(all_gt[..., 1:, :], t)  # SDE 的边际分布
    std = std.view(-1, *([1] * (len(all_gt[..., 1:, :].shape)-1)))
    
    xT = mean + std * z  # [B, P, T, 4] 加噪后的未来轨迹
    xT = torch.cat([all_gt[:, :, :1, :], xT], dim=2)  # [B, P, 1+T, 4] 拼接当前状态
    
    # ========== 步骤 4: 模型前向 ==========
    merged_inputs = {
        **inputs,
        "sampled_trajectories": xT,  # 加噪后的轨迹
        "diffusion_time": t,         # 时间步
    }
    
    _, decoder_output = model(merged_inputs)  # 调用模型
    score = decoder_output["score"]  # [B, P, T, 4] 模型预测的去噪结果
    
    # ========== 步骤 5: 计算损失 ==========
    if model_type == "x_start":
        # x_start 模式：直接预测去噪结果
        dpm_loss = torch.sum((score - all_gt[:, :, 1:, :])**2, dim=-1)  # [B, P, T]
    elif model_type == "score":
        # score 模式：预测分数
        dpm_loss = torch.sum((score * std + z)**2, dim=-1)
    
    # ========== 步骤 6: 分离 ego 和 neighbor 损失 ==========
    loss["ego_planning_loss"] = dpm_loss[:, 0, :].mean()  # Ego 车辆损失
    loss["neighbor_prediction_loss"] = dpm_loss[:, 1:, :][valid_mask].mean()  # 邻居损失
    
    return loss, decoder_output
```

---

### 6. 模型前向 (`diffusion_planner.py`)

**位置**: `diffusion_planner/model/diffusion_planner.py`

**流程**:

```python
class Diffusion_Planner(nn.Module):
    def forward(self, inputs):
        # ========== 步骤 1: Encoder 编码 ==========
        encoder_outputs = self.encoder(inputs)
        # 编码多模态输入：
        # - 邻居车辆历史轨迹
        # - 静态物体
        # - 车道线信息
        # 输出: encoder_outputs['encoding'] [B, N, D]
        
        # ========== 步骤 2: Decoder 解码 ==========
        decoder_outputs = self.decoder(encoder_outputs, inputs)
        # 在训练模式下：
        # - 使用真实轨迹加噪 (sampled_trajectories)
        # - 预测去噪结果
        # 输出: decoder_outputs['score'] [B, P, T, 4]
        
        return encoder_outputs, decoder_outputs
```

---

### 7. Encoder 编码 (`encoder.py`)

**位置**: `diffusion_planner/model/module/encoder.py`

**流程**:

```python
class Encoder(nn.Module):
    def forward(self, inputs):
        # ========== 步骤 1: 分别编码 ==========
        encoding_neighbors, neighbors_mask, neighbor_pos = \
            self.neighbor_encoder(inputs['neighbor_agents_past'])
        # 编码邻居车辆: [B, P, T_past, 8] → [B, P, D]
        
        encoding_static, static_mask, static_pos = \
            self.static_encoder(inputs['static_objects'])
        # 编码静态物体: [B, N_static, 10] → [B, N_static, D]
        
        encoding_lanes, lanes_mask, lane_pos = \
            self.lane_encoder(inputs['lanes'], ...)
        # 编码车道线: [B, N_lane, T_lane, 12] → [B, N_lane, D]
        
        # ========== 步骤 2: 融合编码 ==========
        encoding_input = torch.cat([
            encoding_neighbors,
            encoding_static,
            encoding_lanes
        ], dim=1)  # [B, N_total, D]
        
        # ========== 步骤 3: 位置编码 ==========
        encoding_pos = self.pos_emb(encoding_pos)  # 位置嵌入
        
        # ========== 步骤 4: Self-Attention 融合 ==========
        encoder_outputs['encoding'] = self.fusion(encoding_input, mask)
        # 输出: [B, N_total, D] 上下文编码
        
        return encoder_outputs
```

---

### 8. Decoder 解码 (训练模式) (`decoder.py`)

**位置**: `diffusion_planner/model/module/decoder.py` 第 90-102 行

**流程**:

```python
class Decoder(nn.Module):
    def forward(self, encoder_outputs, inputs):
        # ========== 训练模式 ==========
        if self.training:
            # 从 inputs 中获取加噪后的轨迹
            sampled_trajectories = inputs['sampled_trajectories']  # [B, P, 1+T, 4]
            diffusion_time = inputs['diffusion_time']  # [B]
            
            # ========== DiT 前向 ==========
            score = self.dit(
                sampled_trajectories.reshape(B, P, -1),  # [B, P, (1+T)*4]
                diffusion_time,                          # [B]
                ego_neighbor_encoding,                   # [B, N, D] 上下文
                route_lanes,                            # [B, N_route, T_lane, 12]
                neighbor_current_mask                    # [B, P]
            )
            # 输出: score [B, P, (1+T)*4]
            
            return {
                "score": score.reshape(B, P, -1, 4)  # [B, P, 1+T, 4]
            }
```

---

### 9. DiT 前向 (`decoder.py` 中的 DiT)

**位置**: `diffusion_planner/model/module/decoder.py` 第 212-244 行

**流程**:

```python
class DiT(nn.Module):
    def forward(self, x, t, cross_c, route_lanes, neighbor_current_mask):
        # x: [B, P, output_dim] 加噪后的轨迹
        # t: [B] 时间步
        # cross_c: [B, N, D] 上下文编码
        # route_lanes: [B, N_route, T_lane, 12] 路径车道
        
        # ========== 步骤 1: 投影 ==========
        x = self.preproj(x)  # [B, P, D]
        
        # ========== 步骤 2: Agent 嵌入 ==========
        x_embedding = self.agent_embedding(...)  # Ego/Neighbor 类型嵌入
        x = x + x_embedding
        
        # ========== 步骤 3: 路径编码 ==========
        route_encoding = self.route_encoder(route_lanes)  # [B, D]
        y = route_encoding + self.t_embedder(t)  # 路径编码 + 时间嵌入
        
        # ========== 步骤 4: DiT Blocks ==========
        for block in self.blocks:
            x = block(x, cross_c, y, attn_mask)
            # Cross-Attention: x 与 cross_c (上下文) 交互
            # Self-Attention: x 内部交互
            # 时间条件: y (路径 + 时间)
        
        # ========== 步骤 5: 最终层 ==========
        x = self.final_layer(x, y)  # [B, P, output_dim]
        
        # ========== 步骤 6: 根据模型类型返回 ==========
        if self._model_type == "x_start":
            return x  # 直接返回预测的 x_0
        elif self._model_type == "score":
            return x / (self.marginal_prob_std(t) + 1e-6)  # 返回分数
```

---

## 🔮 推理采样流程详解

### 1. 推理入口

**文件**: `evaluate_model.py` 或 `planner.py`

**执行命令**:
```bash
python evaluate_model.py --checkpoint ... --args_file ...
```

---

### 2. 模型加载和设置

**位置**: `evaluate_model.py` 第 100-129 行

```python
# ========== 创建模型 ==========
model = Diffusion_Planner(config)
model = model.to(device)
model.eval()  # ⚠️ 关键：设置为 eval 模式！

# ========== 加载检查点 ==========
checkpoint = torch.load(args.checkpoint, map_location=device)
state_dict = checkpoint['ema_state_dict']  # 或 'model'
model.load_state_dict(model_state_dict)
```

---

### 3. 推理循环

**位置**: `evaluate_model.py` 第 135-183 行

```python
with torch.no_grad():
    for batch in eval_loader:
        # ========== 步骤 1: 准备输入 ==========
        inputs = {
            'ego_current_state': batch[0].to(device),
            'neighbor_agents_past': batch[2].to(device),
            'lanes': batch[4].to(device),
            ...
        }
        
        # ========== 步骤 2: 归一化 ==========
        inputs = config.observation_normalizer(inputs)
        
        # ========== 步骤 3: 模型推理 (自动触发采样) ==========
        _, outputs = model(inputs)
        predictions = outputs['prediction']  # [B, P, T, 4]
```

---

### 4. 模型前向 (推理模式)

**位置**: `diffusion_planner/model/diffusion_planner.py`

```python
class Diffusion_Planner(nn.Module):
    def forward(self, inputs):
        # ========== 步骤 1: Encoder 编码 (同训练) ==========
        encoder_outputs = self.encoder(inputs)
        # 输出: encoder_outputs['encoding'] [B, N, D]
        
        # ========== 步骤 2: Decoder 解码 (推理模式，自动采样) ==========
        decoder_outputs = self.decoder(encoder_outputs, inputs)
        # 在推理模式下：
        # - 从高斯噪声开始
        # - DPM-Solver 迭代去噪
        # 输出: decoder_outputs['prediction'] [B, P, T, 4]
        
        return encoder_outputs, decoder_outputs
```

---

### 5. Decoder 解码 (推理模式，自动采样)

**位置**: `diffusion_planner/model/module/decoder.py` 第 103-144 行

**详细流程**:

```python
class Decoder(nn.Module):
    def forward(self, encoder_outputs, inputs):
        # ========== 推理模式 ==========
        if not self.training:  # ⚠️ 检测到 eval 模式
            # ========== 步骤 1: 初始化噪声 ==========
            ego_current = inputs['ego_current_state'][:, None, :4]  # [B, 1, 4]
            neighbors_current = inputs["neighbor_agents_past"][:, :Pn, -1, :4]  # [B, P, 4]
            current_states = torch.cat([ego_current, neighbors_current], dim=1)  # [B, P, 4]
            
            # 当前状态 + 随机噪声
            xT = torch.cat([
                current_states[:, :, None],  # [B, P, 1, 4] 当前状态（固定）
                torch.randn(B, P, self._future_len, 4).to(device) * 0.5  # [B, P, T, 4] 未来轨迹的噪声
            ], dim=2).reshape(B, P, -1)  # [B, P, (1+T)*4]
            
            # ========== 步骤 2: 定义状态约束 ==========
            def initial_state_constraint(xt, t, step):
                # 在采样过程中，保持当前状态不变
                xt = xt.reshape(B, P, -1, 4)
                xt[:, :, 0, :] = current_states  # 固定当前状态
                return xt.reshape(B, P, -1)
            
            # ========== 步骤 3: DPM-Solver 采样 ==========
            x0 = dpm_sampler(
                self.dit,  # DiT 模型
                xT,        # 初始噪声 [B, P, (1+T)*4]
                other_model_params={
                    "cross_c": ego_neighbor_encoding,  # 上下文编码
                    "route_lanes": route_lanes,        # 路径车道
                    "neighbor_current_mask": neighbor_current_mask
                },
                dpm_solver_params={
                    "correcting_xt_fn": initial_state_constraint,  # 状态约束
                },
                model_wrapper_params={
                    "classifier_fn": self._guidance_fn,  # 可选的 guidance
                    "guidance_scale": 0.5,
                    "guidance_type": "classifier" if self._guidance_fn else "uncond"
                },
            )
            # 输出: x0 [B, P, (1+T)*4] 去噪后的轨迹
            
            # ========== 步骤 4: 反归一化 ==========
            x0 = self._state_normalizer.inverse(x0.reshape(B, P, -1, 4))[:, :, 1:]
            # 只取未来部分，去掉当前状态: [B, P, T, 4]
            
            return {
                "prediction": x0  # [B, P, T, 4]
            }
```

---

### 6. DPM-Solver 采样 (`sampling.py`)

**位置**: `diffusion_planner/model/diffusion_utils/sampling.py`

**流程**:

```python
def dpm_sampler(model, x_T, ...):
    with torch.no_grad():
        # ========== 步骤 1: 创建噪声调度 ==========
        noise_schedule = dpm.NoiseScheduleVP(schedule='linear')
        
        # ========== 步骤 2: 包装模型函数 ==========
        model_fn = dpm.model_wrapper(
            model,                    # DiT 模型
            noise_schedule,
            model_type=model.model_type,  # "x_start"
            model_kwargs=other_model_params,
            ...
        )
        
        # ========== 步骤 3: 创建 DPM-Solver ==========
        dpm_solver = dpm.DPM_Solver(
            model_fn,
            noise_schedule,
            algorithm_type="dpmsolver++"
        )
        
        # ========== 步骤 4: 执行采样 (迭代去噪) ==========
        sample_dpm = dpm_solver.sample(
            x_T,                    # 初始噪声
            steps=diffusion_steps,  # 采样步数 (默认 10)
            order=2,                # 求解器阶数
            skip_type="logSNR",     # 时间步调度
            method="multistep",      # 多步方法
            denoise_to_zero=True,    # 去噪到 t=0
        )
        # 内部迭代:
        # for step in range(10):
        #     t = get_time_step(step)  # 从 t=1 到 t=0
        #     x_0_pred = model_fn(x_t, t)  # DiT 预测
        #     x_{t-1} = solver_update(x_t, x_0_pred, t)  # 更新
        
        return sample_dpm  # [B, P, (1+T)*4] 去噪后的轨迹
```

---

## 📊 数据流转详解

### 训练时的数据流

```
.npz 文件 (Dataset)
  ↓
Dataset.__getitem__() → 11个tensor
  ↓
DataLoader → batch (11个tensor的batch)
  ↓
train_epoch.py:
  - 转换为 inputs 字典
  - Heading 转换 (angle → cos/sin)
  - 归一化
  ↓
loss.py::diffusion_loss_func():
  - 准备真实轨迹
  - 随机时间步 t
  - 加噪: xT = mean + std * z
  ↓
model(inputs):
  - encoder(inputs) → 上下文编码 [B, N, D]
  - decoder(encoder_outputs, inputs) → score [B, P, T, 4]
  ↓
计算损失: L = ||score - x_0_gt||²
  ↓
反向传播 → 更新参数
```

### 推理时的数据流

```
.npz 文件 (Dataset)
  ↓
Dataset.__getitem__() → 11个tensor
  ↓
DataLoader → batch
  ↓
evaluate_model.py:
  - 转换为 inputs 字典
  - 归一化
  ↓
model.eval() + model(inputs):
  - encoder(inputs) → 上下文编码 [B, N, D]
  - decoder(encoder_outputs, inputs):
    - 初始化噪声: xT = [current_state, random_noise]
    - dpm_sampler() → 迭代去噪 (10步)
      - 每一步: x_0_pred = DiT(x_t, t, context)
      - 更新: x_{t-1} = solver_update(...)
    - 返回: x0 [B, P, T, 4]
  ↓
反归一化 → predictions
  ↓
计算指标 (ADE, FDE, Miss Rate)
```

---

## 📍 关键代码位置

| 功能 | 文件 | 行数 | 说明 |
|------|------|------|------|
| **训练入口** | `train_predictor.py` | 218-223 | `if __name__ == "__main__"` |
| **训练初始化** | `train_predictor.py` | 111-216 | `model_training()` |
| **数据加载** | `dataset.py` | 17-51 | `__getitem__()` |
| **训练循环** | `train_epoch.py` | 11-130 | `train_epoch()` |
| **Loss计算** | `loss.py` | 8-70 | `diffusion_loss_func()` |
| **模型前向** | `diffusion_planner.py` | 20-25 | `forward()` |
| **Encoder** | `encoder.py` | 32-65 | `forward()` |
| **Decoder训练** | `decoder.py` | 90-102 | `forward()` (training) |
| **Decoder推理** | `decoder.py` | 103-144 | `forward()` (inference) |
| **DiT** | `decoder.py` | 212-244 | `DiT.forward()` |
| **采样器** | `sampling.py` | 6-47 | `dpm_sampler()` |
| **DPM-Solver** | `dpm_solver_pytorch.py` | 1047-1245 | `DPM_Solver.sample()` |
| **评估入口** | `evaluate_model.py` | 209-240 | `if __name__ == "__main__"` |

---

## 🎓 总结

### 训练流程
1. **入口**: `torch_run.sh` → `train_predictor.py`
2. **数据**: `.npz` 文件 → `Dataset` → `DataLoader`
3. **训练**: `train_epoch()` → `diffusion_loss_func()` → `model()` → 反向传播
4. **保存**: 每 `save_utd` 个 epoch 保存模型

### 推理流程
1. **入口**: `evaluate_model.py`
2. **加载**: 模型 + 检查点 → `model.eval()`
3. **推理**: `model(inputs)` → 自动触发采样 → `dpm_sampler()` → 迭代去噪
4. **输出**: 预测轨迹 → 计算指标

### 关键区别
- **训练**: 使用真实轨迹加噪，直接计算损失
- **推理**: 从噪声开始，DPM-Solver 迭代去噪生成轨迹

---

## 🔗 相关文档

- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)
- [采样与评估分析](./SAMPLING_AND_EVALUATION_ANALYSIS.md)
- [推理与采样流程](./INFERENCE_AND_SAMPLING_FLOW.md)
- [评估指南](./EVALUATION_GUIDE.md)

