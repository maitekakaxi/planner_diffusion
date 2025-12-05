# Diffusion-Planner 模型数据流转详细分析

## 📋 概述

本文档详细分析 Diffusion-Planner 模型内部的数据流转过程，包括：
- 模型输入格式和维度
- Encoder 的数据处理流程
- Decoder 的数据处理流程
- 每一步的维度变化
- 训练和推理的区别

---

## 🎯 模型整体架构

```
输入 (inputs)
  ↓
Encoder
  ├── AgentFusionEncoder (邻车编码)
  ├── StaticFusionEncoder (静态物体编码)
  ├── LaneFusionEncoder (车道编码)
  └── FusionEncoder (融合编码)
  ↓
encoder_outputs
  ↓
Decoder
  ├── RouteEncoder (路径编码)
  └── DiT (Diffusion Transformer)
      ├── 训练: 预测去噪结果
      └── 推理: DPM-Solver 采样
  ↓
decoder_outputs
```

---

## 📥 1. 模型输入 (inputs)

### 输入字典结构

**位置**: `diffusion_planner.py::forward()` 第 20 行

```python
inputs = {
    'ego_current_state': torch.Tensor,        # [B, 10]
    'neighbor_agents_past': torch.Tensor,    # [B, 32, 21, 11]
    'lanes': torch.Tensor,                    # [B, 70, 20, 12]
    'lanes_speed_limit': torch.Tensor,        # [B, 70, 1]
    'lanes_has_speed_limit': torch.Tensor,   # [B, 70, 1]
    'route_lanes': torch.Tensor,             # [B, 25, 20, 12]
    'route_lanes_speed_limit': torch.Tensor, # [B, 25, 1]
    'route_lanes_has_speed_limit': torch.Tensor, # [B, 25, 1]
    'static_objects': torch.Tensor,          # [B, 5, 10]
    
    # 训练时额外输入
    'sampled_trajectories': torch.Tensor,    # [B, P, 1+T, 4] (训练时)
    'diffusion_time': torch.Tensor,          # [B] (训练时)
}
```

### 输入维度详解

| 输入 | 维度 | 说明 |
|------|------|------|
| `ego_current_state` | `[B, 10]` | Ego当前状态: (x, y, cos, sin, vx, vy, ax, ay, steering, yaw_rate) |
| `neighbor_agents_past` | `[B, 32, 21, 11]` | 邻车历史: (32辆车, 21个时间步, 11维特征) |
| `lanes` | `[B, 70, 20, 12]` | 车道: (70条车道, 每条20个点, 12维特征) |
| `route_lanes` | `[B, 25, 20, 12]` | 路径车道: (25条, 每条20个点, 12维特征) |
| `static_objects` | `[B, 5, 10]` | 静态物体: (5个, 10维特征) |

**关键**: 所有维度都是**固定的**，不会变化

---

## 🔄 2. Encoder 数据流转

### 2.1 Encoder 输入

**位置**: `encoder.py::forward()` 第 32 行

```python
neighbors = inputs['neighbor_agents_past']  # [B, 32, 21, 11]
static = inputs['static_objects']           # [B, 5, 10]
lanes = inputs['lanes']                     # [B, 70, 20, 12]
```

### 2.2 AgentFusionEncoder (邻车编码)

**位置**: `encoder.py::AgentFusionEncoder.forward()` 第 104 行

**输入**: `neighbors` - `[B, 32, 21, 11]`
- B: batch size
- 32: 固定数量的邻车
- 21: 历史时间步数
- 11: 特征维度 (x, y, cos, sin, vx, vy, w, l, type(3))

**处理流程**:
```python
# 1. 提取类型和特征
neighbor_type = x[:, :, -1, 8:]  # [B, 32, 3] (类型one-hot)
x = x[..., :8]                   # [B, 32, 21, 8] (位置和速度特征)

# 2. 提取位置信息
pos = x[:, :, -1, :7].clone()    # [B, 32, 7] (最后一个时间步的位置)

# 3. 生成mask（标记有效车辆）
mask_v = torch.sum(torch.ne(x[..., :8], 0), dim=-1) == 0  # [B, 32, 21]
mask_p = torch.sum(~mask_v, dim=-1) == 0                  # [B, 32]

# 4. 添加mask作为特征
x = torch.cat([x, (~mask_v).float().unsqueeze(-1)], dim=-1)  # [B, 32, 21, 9]

# 5. 展平并过滤有效车辆
x = x.view(B * 32, 21, 9)         # [B*32, 21, 9]
valid_indices = ~mask_p.view(-1)  # [B*32]
x = x[valid_indices]              # [N_valid, 21, 9] (N_valid <= B*32)

# 6. Channel投影
x = channel_pre_project(x)        # [N_valid, 21, 128]

# 7. Token投影
x = x.permute(0, 2, 1)            # [N_valid, 128, 21]
x = token_pre_project(x)          # [N_valid, 128, 64]
x = x.permute(0, 2, 1)            # [N_valid, 64, 128]

# 8. Mixer Blocks
for block in self.blocks:
    x = block(x)                  # [N_valid, 64, 128]

# 9. Pooling
x = torch.mean(x, dim=1)         # [N_valid, 128]

# 10. 类型嵌入
type_embedding = self.type_emb(neighbor_type[valid_indices])  # [N_valid, 128]
x = x + type_embedding            # [N_valid, 128]

# 11. 最终投影
x = emb_project(norm(x))         # [N_valid, 192]

# 12. 填充回固定大小
x_result = torch.zeros((B * 32, 192), device=x.device)
x_result[valid_indices] = x       # 填充有效部分
x_result = x_result.view(B, 32, 192)  # [B, 32, 192]
```

**输出**:
- `encoding_neighbors`: `[B, 32, 192]` - 邻车编码
- `neighbors_mask`: `[B, 32]` - 邻车mask（True=无效）
- `neighbor_pos`: `[B, 32, 7]` - 邻车位置信息

### 2.3 StaticFusionEncoder (静态物体编码)

**位置**: `encoder.py::StaticFusionEncoder.forward()` 第 156 行

**输入**: `static` - `[B, 5, 10]`
- B: batch size
- 5: 固定数量的静态物体
- 10: 特征维度

**处理流程**:
```python
# 1. 提取位置
pos = x[:, :, :7].clone()         # [B, 5, 7]

# 2. 生成mask
mask_p = torch.sum(torch.ne(x[..., :10], 0), dim=-1) == 0  # [B, 5]

# 3. 过滤有效物体
valid_indices = ~mask_p.view(-1)  # [B*5]
x = x.view(B * 5, -1)[valid_indices]  # [N_valid, 10]

# 4. 投影
x = self.projection(x)           # [N_valid, 192]

# 5. 填充回固定大小
x_result = torch.zeros((B * 5, 192), device=x.device)
x_result[valid_indices] = x
x_result = x_result.view(B, 5, 192)  # [B, 5, 192]
```

**输出**:
- `encoding_static`: `[B, 5, 192]` - 静态物体编码
- `static_mask`: `[B, 5]` - 静态物体mask
- `static_pos`: `[B, 5, 7]` - 静态物体位置

### 2.4 LaneFusionEncoder (车道编码)

**位置**: `encoder.py::LaneFusionEncoder.forward()` 第 201 行

**输入**: 
- `lanes`: `[B, 70, 20, 12]` - 车道点
- `lanes_speed_limit`: `[B, 70, 1]` - 速度限制
- `lanes_has_speed_limit`: `[B, 70, 1]` - 是否有速度限制

**处理流程**:
```python
# 1. 提取交通灯和特征
traffic = x[:, :, 0, 8:]          # [B, 70, 4] (交通灯)
x = x[..., :8]                    # [B, 70, 20, 8] (车道点特征)

# 2. 提取位置（中间点）
pos = x[:, :, int(lane_len/2), :7].clone()  # [B, 70, 7]

# 3. 生成mask
mask_v = torch.sum(torch.ne(x[..., :8], 0), dim=-1) == 0  # [B, 70, 20]
mask_p = torch.sum(~mask_v, dim=-1) == 0                   # [B, 70]

# 4. 过滤有效车道
x = x.view(B * 70, 20, 8)
valid_indices = ~mask_p.view(-1)
x = x[valid_indices]              # [N_valid, 20, 8]

# 5. Channel和Token投影
x = channel_pre_project(x)        # [N_valid, 20, 128]
x = x.permute(0, 2, 1)            # [N_valid, 128, 20]
x = token_pre_project(x)          # [N_valid, 128, 64]
x = x.permute(0, 2, 1)            # [N_valid, 64, 128]

# 6. Mixer Blocks
for block in self.blocks:
    x = block(x)                  # [N_valid, 64, 128]

# 7. Pooling
x = torch.mean(x, dim=1)         # [N_valid, 128]

# 8. 速度限制和交通灯嵌入
speed_limit_embedding = ...       # [N_valid, 128]
traffic_light_embedding = ...     # [N_valid, 128]
x = x + speed_limit_embedding + traffic_light_embedding

# 9. 最终投影
x = emb_project(norm(x))         # [N_valid, 192]

# 10. 填充回固定大小
x_result = torch.zeros((B * 70, 192), device=x.device)
x_result[valid_indices] = x
x_result = x_result.view(B, 70, 192)  # [B, 70, 192]
```

**输出**:
- `encoding_lanes`: `[B, 70, 192]` - 车道编码
- `lanes_mask`: `[B, 70]` - 车道mask
- `lane_pos`: `[B, 70, 7]` - 车道位置

### 2.5 FusionEncoder (融合编码)

**位置**: `encoder.py::Encoder.forward()` 第 53-63 行

**输入**:
- `encoding_neighbors`: `[B, 32, 192]`
- `encoding_static`: `[B, 5, 192]`
- `encoding_lanes`: `[B, 70, 192]`

**处理流程**:
```python
# 1. 拼接所有编码
encoding_input = torch.cat([
    encoding_neighbors,  # [B, 32, 192]
    encoding_static,    # [B, 5, 192]
    encoding_lanes      # [B, 70, 192]
], dim=1)               # [B, 107, 192] (32+5+70=107)

# 2. 拼接位置信息
encoding_pos = torch.cat([
    neighbor_pos,       # [B, 32, 7]
    static_pos,         # [B, 5, 7]
    lane_pos            # [B, 70, 7]
], dim=1)               # [B, 107, 7]

# 3. 拼接mask
encoding_mask = torch.cat([
    neighbors_mask,     # [B, 32]
    static_mask,        # [B, 5]
    lanes_mask          # [B, 70]
], dim=1)               # [B, 107]

# 4. 位置嵌入
encoding_pos = encoding_pos.view(B * 107, 7)  # [B*107, 7]
encoding_pos = self.pos_emb(encoding_pos[~encoding_mask.view(-1)])  # [N_valid, 192]
encoding_pos_result = torch.zeros((B * 107, 192), device=encoding_pos.device)
encoding_pos_result[~encoding_mask.view(-1)] = encoding_pos
encoding_pos_result = encoding_pos_result.view(B, 107, 192)  # [B, 107, 192]

# 5. 添加位置嵌入
encoding_input = encoding_input + encoding_pos_result  # [B, 107, 192]

# 6. Self-Attention融合
encoding = self.fusion(encoding_input, encoding_mask)  # [B, 107, 192]
```

**输出**:
- `encoder_outputs['encoding']`: `[B, 107, 192]` - 融合后的上下文编码
  - 107 = 32 (邻车) + 5 (静态物体) + 70 (车道)
  - 192 = hidden_dim

---

## 🔄 3. Decoder 数据流转

### 3.1 Decoder 输入

**位置**: `decoder.py::forward()` 第 43 行

**输入**:
- `encoder_outputs['encoding']`: `[B, 107, 192]` - 上下文编码
- `inputs`: 包含当前状态、路径车道等

### 3.2 提取当前状态

**位置**: `decoder.py::forward()` 第 75-81 行

```python
# 提取ego当前状态
ego_current = inputs['ego_current_state'][:, None, :4]  # [B, 1, 4] (x, y, cos, sin)

# 提取邻车当前状态（最后一个时间步）
neighbors_current = inputs["neighbor_agents_past"][:, :10, -1, :4]  # [B, 10, 4]

# 生成mask
neighbor_current_mask = torch.sum(torch.ne(neighbors_current[..., :4], 0), dim=-1) == 0  # [B, 10]

# 拼接当前状态
current_states = torch.cat([ego_current, neighbors_current], dim=1)  # [B, 11, 4]
# P = 11 = 1 (ego) + 10 (neighbors)
```

### 3.3 RouteEncoder (路径编码)

**位置**: `decoder.py::RouteEncoder.forward()` 第 161 行

**输入**: `route_lanes` - `[B, 25, 20, 12]`

**处理流程**:
```python
# 1. 只使用位置信息
x = route_lanes[..., :4]         # [B, 25, 20, 4] (x, y, x'-x, y'-y)

# 2. 生成mask
mask_v = torch.sum(torch.ne(x[..., :4], 0), dim=-1) == 0  # [B, 25, 20]
mask_p = torch.sum(~mask_v, dim=-1) == 0                   # [B, 25]
mask_b = torch.sum(~mask_p, dim=-1) == 0                   # [B]

# 3. 展平
x = x.view(B, 25 * 20, 4)         # [B, 500, 4]
valid_indices = ~mask_b.view(-1)  # [B]
x = x[valid_indices]              # [N_valid, 500, 4]

# 4. Channel和Token投影
x = channel_pre_project(x)        # [N_valid, 500, 64]
x = x.permute(0, 2, 1)            # [N_valid, 64, 500]
x = token_pre_project(x)          # [N_valid, 64, 32]
x = x.permute(0, 2, 1)            # [N_valid, 32, 64]

# 5. Mixer Block
x = self.Mixer(x)                 # [N_valid, 32, 64]

# 6. Pooling
x = torch.mean(x, dim=1)          # [N_valid, 64]

# 7. 最终投影
x = emb_project(norm(x))         # [N_valid, 192]

# 8. 填充回固定大小
x_result = torch.zeros((B, 192), device=x.device)
x_result[valid_indices] = x       # [B, 192]
```

**输出**: `route_encoding` - `[B, 192]` - 路径编码

### 3.4 DiT (Diffusion Transformer) - 训练模式

**位置**: `decoder.py::forward()` 第 90-102 行

**输入**:
- `sampled_trajectories`: `[B, P, 1+T, 4]` - 加噪后的轨迹
- `diffusion_time`: `[B]` - 扩散时间步

**处理流程**:
```python
# 1. 展平轨迹
sampled_trajectories = sampled_trajectories.reshape(B, P, -1)  # [B, 11, (1+80)*4] = [B, 11, 324]

# 2. DiT前向
score = self.dit(
    sampled_trajectories,  # [B, 11, 324]
    diffusion_time,        # [B]
    ego_neighbor_encoding, # [B, 107, 192]
    route_lanes,           # [B, 25, 20, 12]
    neighbor_current_mask  # [B, 10]
)

# 3. 重塑
score = score.reshape(B, P, -1, 4)  # [B, 11, 81, 4]
score = score[:, :, 1:, :]          # [B, 11, 80, 4] (去掉当前状态)
```

**输出**: `score` - `[B, 11, 80, 4]` - 预测的去噪结果

### 3.5 DiT (Diffusion Transformer) - 推理模式

**位置**: `decoder.py::forward()` 第 103-144 行

**处理流程**:
```python
# 1. 初始化噪声
xT = torch.cat([
    current_states[:, :, None],  # [B, 11, 1, 4] (当前状态)
    torch.randn(B, 11, 80, 4).to(device) * 0.5  # [B, 11, 80, 4] (随机噪声)
], dim=2)                         # [B, 11, 81, 4]
xT = xT.reshape(B, 11, -1)        # [B, 11, 324]

# 2. DPM-Solver采样
x0 = dpm_sampler(
    self.dit,
    xT,                            # [B, 11, 324]
    ...
)

# 3. 重塑并反归一化
x0 = x0.reshape(B, 11, 81, 4)     # [B, 11, 81, 4]
x0 = x0[:, :, 1:, :]              # [B, 11, 80, 4] (去掉当前状态)
x0 = self._state_normalizer.inverse(x0)  # 反归一化
```

**输出**: `prediction` - `[B, 11, 80, 4]` - 预测轨迹

### 3.6 DiT 内部处理

**位置**: `decoder.py::DiT.forward()` 第 212 行

**输入**:
- `x`: `[B, P, 324]` - 轨迹（加噪后或噪声）
- `t`: `[B]` - 扩散时间步
- `cross_c`: `[B, 107, 192]` - 上下文编码
- `route_lanes`: `[B, 25, 20, 12]` - 路径车道
- `neighbor_current_mask`: `[B, 10]` - 邻车mask

**处理流程**:
```python
# 1. 轨迹投影
x = self.preproj(x)               # [B, 11, 324] → [B, 11, 192]

# 2. Agent类型嵌入
x_embedding = agent_embedding      # [B, 11, 192] (ego=0, neighbor=1)
x = x + x_embedding                # [B, 11, 192]

# 3. 路径编码
route_encoding = self.route_encoder(route_lanes)  # [B, 192]

# 4. 时间步嵌入
t_emb = self.t_embedder(t)         # [B, 192]
y = route_encoding + t_emb         # [B, 192]

# 5. Attention mask
attn_mask = torch.zeros((B, 11), dtype=torch.bool)
attn_mask[:, 1:] = neighbor_current_mask  # [B, 11]

# 6. DiT Blocks (Cross-Attention)
for block in self.blocks:
    x = block(x, cross_c, y, attn_mask)  # [B, 11, 192]
    # block内部:
    #   - Self-Attention: x与自身交互
    #   - Cross-Attention: x与cross_c交互
    #   - MLP: 特征变换

# 7. 最终层
x = self.final_layer(x, y)         # [B, 11, 324]

# 8. 根据模型类型处理
if model_type == "x_start":
    return x                        # [B, 11, 324] (预测的去噪数据)
elif model_type == "score":
    return x / (marginal_prob_std(t) + 1e-6)  # [B, 11, 324] (分数)
```

**输出**: `[B, 11, 324]` - 预测结果

---

## 📊 4. 完整数据流维度变化

### 训练时

```
输入:
  inputs: Dict
    - neighbor_agents_past: [B, 32, 21, 11]
    - lanes: [B, 70, 20, 12]
    - static_objects: [B, 5, 10]
    - sampled_trajectories: [B, 11, 81, 4]
    - diffusion_time: [B]
  ↓
Encoder:
  AgentFusionEncoder:
    [B, 32, 21, 11] → [B, 32, 192]
  StaticFusionEncoder:
    [B, 5, 10] → [B, 5, 192]
  LaneFusionEncoder:
    [B, 70, 20, 12] → [B, 70, 192]
  FusionEncoder:
    [B, 107, 192] → [B, 107, 192]
  ↓
encoder_outputs:
  encoding: [B, 107, 192]
  ↓
Decoder:
  RouteEncoder:
    [B, 25, 20, 12] → [B, 192]
  DiT:
    [B, 11, 324] + [B] + [B, 107, 192] → [B, 11, 324]
  ↓
decoder_outputs:
  score: [B, 11, 80, 4]
```

### 推理时

```
输入:
  inputs: Dict
    - neighbor_agents_past: [B, 32, 21, 11]
    - lanes: [B, 70, 20, 12]
    - static_objects: [B, 5, 10]
  ↓
Encoder:
  (同上)
  ↓
encoder_outputs:
  encoding: [B, 107, 192]
  ↓
Decoder:
  1. 初始化噪声:
     current_states: [B, 11, 4]
     xT: [B, 11, 324] = [current_states, random_noise]
  2. DPM-Solver采样:
     for step in range(10):
         x_0_pred = DiT(x_t, t, cross_c, route_lanes)
         x_{t-1} = solver_update(x_t, x_0_pred, t)
  3. 反归一化:
     x0: [B, 11, 80, 4]
  ↓
decoder_outputs:
  prediction: [B, 11, 80, 4]
```

---

## 🔍 5. 关键维度变化点

### Encoder 维度变化

| 模块 | 输入维度 | 输出维度 | 说明 |
|------|---------|---------|------|
| **AgentFusionEncoder** | `[B, 32, 21, 11]` | `[B, 32, 192]` | 邻车历史 → 邻车编码 |
| **StaticFusionEncoder** | `[B, 5, 10]` | `[B, 5, 192]` | 静态物体 → 静态编码 |
| **LaneFusionEncoder** | `[B, 70, 20, 12]` | `[B, 70, 192]` | 车道 → 车道编码 |
| **FusionEncoder** | `[B, 107, 192]` | `[B, 107, 192]` | 融合编码（Self-Attention） |

### Decoder 维度变化

| 模块 | 输入维度 | 输出维度 | 说明 |
|------|---------|---------|------|
| **RouteEncoder** | `[B, 25, 20, 12]` | `[B, 192]` | 路径车道 → 路径编码 |
| **DiT.preproj** | `[B, 11, 324]` | `[B, 11, 192]` | 轨迹投影 |
| **DiT.blocks** | `[B, 11, 192]` | `[B, 11, 192]` | Transformer块（维度不变） |
| **DiT.final_layer** | `[B, 11, 192]` | `[B, 11, 324]` | 输出投影 |
| **输出重塑** | `[B, 11, 324]` | `[B, 11, 80, 4]` | 重塑为轨迹格式 |

---

## 🎯 6. 关键理解点

### 1. 维度固定性

**所有维度都是固定的**:
- ✅ 输入维度固定
- ✅ 中间处理维度固定
- ✅ 输出维度固定

**不会变化的原因**:
- 数据预处理已经固定了维度
- 使用mask标记有效/无效数据
- 模型架构设计为固定维度

### 2. Mask 机制

**Mask 的作用**:
- 标记哪些车辆/车道/物体是有效的
- 模型使用mask避免处理无效数据
- 在Attention中mask无效位置

**Mask 生成**:
```python
# 检测全零位置
mask = torch.sum(torch.ne(x, 0), dim=-1) == 0
```

### 3. 编码融合

**融合策略**:
- 邻车、静态物体、车道分别编码
- 拼接后通过Self-Attention融合
- 生成统一的上下文编码

### 4. 轨迹表示

**轨迹格式**:
- 输入（训练）: `[B, P, 1+T, 4]` = `[B, 11, 81, 4]`
  - 1: 当前状态
  - T=80: 未来时间步
  - 4: (x, y, cos, sin)
- 输出: `[B, P, T, 4]` = `[B, 11, 80, 4]`
  - 只包含未来轨迹（去掉当前状态）

---

## 📝 7. 完整代码流程

### 训练时完整流程

```python
# 1. 模型输入
inputs = {
    'neighbor_agents_past': [B, 32, 21, 11],
    'lanes': [B, 70, 20, 12],
    'static_objects': [B, 5, 10],
    'sampled_trajectories': [B, 11, 81, 4],
    'diffusion_time': [B],
    ...
}

# 2. Encoder
encoder_outputs = encoder(inputs)
# encoding: [B, 107, 192]

# 3. Decoder
decoder_outputs = decoder(encoder_outputs, inputs)
# score: [B, 11, 80, 4]

# 4. 计算损失
loss = compute_loss(score, ground_truth)
```

### 推理时完整流程

```python
# 1. 模型输入
inputs = {
    'neighbor_agents_past': [B, 32, 21, 11],
    'lanes': [B, 70, 20, 12],
    'static_objects': [B, 5, 10],
    ...
}

# 2. Encoder
encoder_outputs = encoder(inputs)
# encoding: [B, 107, 192]

# 3. Decoder (推理模式)
# 3.1 初始化噪声
xT = [current_states, random_noise]  # [B, 11, 324]

# 3.2 DPM-Solver采样
x0 = dpm_sampler(dit, xT, ...)  # [B, 11, 324]

# 3.3 反归一化和重塑
prediction = inverse_normalize(x0[:, :, 1:, :])  # [B, 11, 80, 4]

# 4. 输出
decoder_outputs = {'prediction': prediction}
```

---

## 🔗 8. 代码位置总结

| 功能 | 文件 | 行数 |
|------|------|------|
| **模型入口** | `diffusion_planner.py` | 20-25 |
| **Encoder入口** | `encoder.py` | 32-65 |
| **Agent编码** | `encoder.py` | 104-145 |
| **Static编码** | `encoder.py` | 156-179 |
| **Lane编码** | `encoder.py` | 201-266 |
| **Fusion编码** | `encoder.py` | 281-288 |
| **Decoder入口** | `decoder.py` | 43-144 |
| **Route编码** | `decoder.py` | 161-190 |
| **DiT处理** | `decoder.py` | 212-244 |
| **DiT Block** | `dit.py` | 88-101 |

---

## 📚 总结

### 关键要点

1. **维度固定**: 所有输入输出维度都是固定的，不会变化
2. **编码融合**: 多模态信息（邻车、车道、静态物体）分别编码后融合
3. **Mask机制**: 使用mask标记有效/无效数据，避免处理填充数据
4. **训练/推理区别**: 
   - 训练: 直接预测去噪结果
   - 推理: DPM-Solver采样生成轨迹

### 数据流转

```
输入 (固定维度)
  ↓
Encoder (多模态编码 + 融合)
  ↓
上下文编码 [B, 107, 192]
  ↓
Decoder (路径编码 + DiT)
  ↓
输出 (固定维度)
  - 训练: score [B, 11, 80, 4]
  - 推理: prediction [B, 11, 80, 4]
```

**关键**: 虽然原始场景中车辆数量会变化，但经过预处理后，所有维度都是固定的。模型只需要处理固定维度的输入，通过mask机制区分有效和无效数据。

