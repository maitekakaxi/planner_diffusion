# Diffusion-Planner 训练和推理去噪过程分析

## 📋 核心问题

**网络预测是基于分数的（score）还是基于预测真值（x_start）？**

答案是：**取决于配置参数 `diffusion_model_type`**，代码支持两种模式。

---

## 🔍 模型类型配置

### 支持的模型类型

从 `decoder.py` 第 194-198 行可以看到：

```python
def __init__(self, sde: SDE, route_encoder: nn.Module, depth, output_dim, 
             hidden_dim=192, heads=6, dropout=0.1, mlp_ratio=4.0, 
             model_type="x_start"):
    assert model_type in ["score", "x_start"], f"Unknown model type: {model_type}"
    self._model_type = model_type
```

**两种模式**：
1. **`"score"`**: 分数预测模型（Score-based Model）
2. **`"x_start"`**: 数据预测模型（Data Prediction Model）

---

## 🎯 训练过程分析

### 1. 前向传播流程

**位置**: `decoder.py::forward()` 第 90-102 行

```python
if self.training:
    sampled_trajectories = inputs['sampled_trajectories'].reshape(B, P, -1)
    diffusion_time = inputs['diffusion_time']
    
    return {
        "score": self.dit(
            sampled_trajectories,  # 加噪后的轨迹
            diffusion_time,        # 扩散时间 t
            ego_neighbor_encoding,
            route_lanes,
            neighbor_current_mask
        ).reshape(B, P, -1, 4)
    }
```

**输入**:
- `sampled_trajectories`: 加噪后的轨迹 `x_t`（包含当前状态 + 加噪的未来轨迹）
- `diffusion_time`: 随机采样时间步 `t ~ U(ε, 1)`

**输出**:
- `score`: 模型预测（无论模型类型，都叫 `score`）

### 2. DiT 网络输出处理

**位置**: `decoder.py::DiT.forward()` 第 239-244 行

```python
x = self.final_layer(x, y)  # 网络原始输出

if self._model_type == "score":
    # 分数模式：归一化为分数函数
    return x / (self.marginal_prob_std(t)[:, None, None] + 1e-6)
elif self._model_type == "x_start":
    # 数据预测模式：直接返回预测的去噪数据
    return x
```

**关键区别**:

| 模型类型 | 网络输出 | 最终输出 | 含义 |
|---------|---------|---------|------|
| `"score"` | `x` | `x / σ_t` | **分数函数** `s_θ(x_t, t)` |
| `"x_start"` | `x` | `x` | **预测的真值** `x_0` |

### 3. 损失函数计算

**位置**: `loss.py` 第 54-57 行

```python
score = decoder_output["score"][:, :, 1:, :]  # [B, P, T, 4]

if model_type == "score":
    # 分数匹配损失
    dpm_loss = torch.sum((score * std + z)**2, dim=-1)
elif model_type == "x_start":
    # 直接预测损失
    dpm_loss = torch.sum((score - all_gt[:, :, 1:, :])**2, dim=-1)
```

**损失函数详解**:

#### Score-based 损失 (`model_type == "score"`)

```python
dpm_loss = (score * std + z)^2
```

**推导**:
- 真实分数: `s(x_t, t) = -∇_{x_t} log p_t(x_t)`
- 在 VP-SDE 中: `s(x_t, t) = -(x_t - α_t * x_0) / (σ_t^2)`
- 其中 `x_t = α_t * x_0 + σ_t * z`，所以 `s(x_t, t) = -z / σ_t`
- 因此: `score * σ_t ≈ -z`，即 `score * σ_t + z ≈ 0`

**损失含义**: 让模型预测的分数 `score` 匹配真实分数 `-z / σ_t`

#### Data Prediction 损失 (`model_type == "x_start"`)

```python
dpm_loss = (score - all_gt)^2
```

**损失含义**: 直接让模型预测的去噪数据 `score`（即预测的 `x_0`）匹配真实数据 `all_gt`

---

## 🔄 推理过程分析

### 1. 采样流程

**位置**: `decoder.py::forward()` 第 103-144 行

```python
else:  # inference mode
    # 初始化噪声
    xT = torch.cat([
        current_states[:, :, None],  # 当前状态（固定）
        torch.randn(B, P, self._future_len, 4).to(current_states.device) * 0.5
    ], dim=2).reshape(B, P, -1)
    
    # DPM-Solver 采样
    x0 = dpm_sampler(
        self.dit,  # 模型
        xT,        # 初始噪声
        ...
        model_wrapper_params={
            ...
            "model_type": self.dit.model_type  # 传递模型类型
        }
    )
    
    # 反归一化
    x0 = self._state_normalizer.inverse(x0.reshape(B, P, -1, 4))[:, :, 1:]
    
    return {"prediction": x0}
```

### 2. DPM-Solver 中的模型包装

**位置**: `dpm_solver_pytorch.py` 第 280-330 行

```python
def noise_pred_fn(x, t_continuous, cond=None):
    model_output = model(x, t_input, **model_kwargs)
    
    if model_type == "noise":
        return model_output
    elif model_type == "x_start":
        # 从 x_0 预测转换为噪声预测
        alpha_t, sigma_t = noise_schedule.marginal_alpha(t), noise_schedule.marginal_std(t)
        return (x - alpha_t * model_output) / sigma_t
    elif model_type == "score":
        # 从分数转换为噪声预测
        sigma_t = noise_schedule.marginal_std(t_continuous)
        return -sigma_t * model_output
```

**关键转换**:

| 模型类型 | 模型输出 | 转换为噪声 | 公式 |
|---------|---------|-----------|------|
| `"x_start"` | `x_0` | `(x_t - α_t * x_0) / σ_t` | 利用 `x_t = α_t * x_0 + σ_t * z` |
| `"score"` | `s_θ(x_t, t)` | `-σ_t * s_θ(x_t, t)` | 利用 `s(x_t, t) = -z / σ_t` |

**为什么需要转换？**
- DPM-Solver 内部统一使用**噪声预测**进行采样
- 无论模型训练时预测什么，都需要转换为噪声预测

---

## 📊 完整流程对比

### Score-based 模式 (`model_type == "score"`)

```
训练:
  输入: x_t (加噪数据), t
  网络输出: s_θ(x_t, t) (分数)
  损失: ||s_θ(x_t, t) * σ_t + z||²
        = ||-z + z||² = 0 (理想情况)

推理:
  输入: x_T (纯噪声), t
  网络输出: s_θ(x_T, t) (分数)
  DPM-Solver 转换: noise = -σ_t * s_θ(x_T, t)
  采样: 使用噪声预测进行去噪
  输出: x_0 (去噪后的轨迹)
```

### Data Prediction 模式 (`model_type == "x_start"`)

```
训练:
  输入: x_t (加噪数据), t
  网络输出: x_0_pred (预测的真值)
  损失: ||x_0_pred - x_0_true||²

推理:
  输入: x_T (纯噪声), t
  网络输出: x_0_pred (预测的真值)
  DPM-Solver 转换: noise = (x_T - α_t * x_0_pred) / σ_t
  采样: 使用噪声预测进行去噪
  输出: x_0 (去噪后的轨迹)
```

---

## 🔬 数学原理

### VP-SDE (Variance Preserving SDE)

**SDE 定义**:
```
dx = -β(t)/2 * x * dt + √β(t) * dW_t
```

**边际分布**:
```
p_t(x_t | x_0) = N(x_t; α_t * x_0, σ_t^2 * I)
```

其中:
- `α_t = exp(-0.25 * t² * (β_max - β_min) - 0.5 * β_min * t)`
- `σ_t = √(1 - α_t²)`

### 分数函数 (Score Function)

**定义**:
```
s(x_t, t) = ∇_{x_t} log p_t(x_t)
```

**在 VP-SDE 中**:
```
s(x_t, t) = -(x_t - α_t * x_0) / σ_t²
          = -z / σ_t  (其中 z 是噪声)
```

### 两种训练目标的等价性

**Score Matching**:
```
L_score = E[||s_θ(x_t, t) - s(x_t, t)||²]
        = E[||s_θ(x_t, t) + z / σ_t||²]
```

**Data Prediction**:
```
L_data = E[||x_0_pred - x_0||²]
```

**关系**:
- 如果 `x_0_pred` 准确，可以推导出 `s_θ(x_t, t) = -(x_t - α_t * x_0_pred) / σ_t²`
- 两种目标在理论上等价，但实现和数值稳定性不同

---

## 💡 实际配置

### 检查当前配置

从 `args.json` 中查看 `diffusion_model_type` 的值：

```bash
grep diffusion_model_type /mnt/workspace/Diffusion-Planner/training_log/.../args.json
```

### 推荐配置

- **`"x_start"`**: 
  - ✅ 更直观（直接预测去噪数据）
  - ✅ 训练更稳定
  - ✅ 常用于图像生成（DDPM, DPM-Solver）
  - ⚠️ 需要 DPM-Solver 转换

- **`"score"`**: 
  - ✅ 更符合 SDE 理论
  - ✅ 直接学习分数函数
  - ⚠️ 需要归一化处理
  - ⚠️ 数值稳定性可能较差

---

## 🎯 总结

### 关键点

1. **模型类型可配置**: 通过 `diffusion_model_type` 参数选择 `"score"` 或 `"x_start"`

2. **训练时**:
   - `"score"`: 预测分数函数，损失为分数匹配
   - `"x_start"`: 预测去噪数据，损失为直接预测

3. **推理时**:
   - 两种模式都通过 DPM-Solver 采样
   - DPM-Solver 内部统一转换为噪声预测
   - 最终输出都是去噪后的轨迹 `x_0`

4. **等价性**:
   - 两种模式在理论上等价
   - 但实现细节和数值特性不同

### 代码位置

- **模型类型定义**: `decoder.py::DiT.__init__()` 第 194 行
- **输出处理**: `decoder.py::DiT.forward()` 第 239-244 行
- **损失计算**: `loss.py` 第 54-57 行
- **采样转换**: `dpm_solver_pytorch.py` 第 280-330 行

---

## 📚 参考文献

1. **Score-based Models**: 
   - Song et al., "Score-Based Generative Modeling through Stochastic Differential Equations", ICLR 2021

2. **DPM-Solver**:
   - Lu et al., "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps", NeurIPS 2022

3. **VP-SDE**:
   - Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020

