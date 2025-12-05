# 初始噪声尺度 (0.5) 的解释

## 📋 问题

在 `decoder.py` 第 105 行，推理时初始化噪声使用了：

```python
torch.randn(B, P, self._future_len, 4).to(current_states.device) * 0.5
```

**问题**: 为什么初始噪声要乘以 `0.5`，而不是使用标准正态分布 `N(0, 1)`？

---

## 🔍 分析

### 1. 训练时的噪声添加

**位置**: `diffusion_planner/loss.py` 第 33-42 行

```python
# 训练时
t = torch.rand(B, device=gt_future.device) * (1 - eps) + eps  # [B,] t ~ U(ε, 1)
z = torch.randn_like(gt_future, device=gt_future.device)    # [B, P, T, 4] N(0, 1)

all_gt = torch.cat([current_states[:, :, None, :], norm(gt_future)], dim=2)
mean, std = marginal_prob(all_gt[..., 1:, :], t)  # 计算边际分布的 mean 和 std
std = std.view(-1, *([1] * (len(all_gt[..., 1:, :].shape)-1)))

xT = mean + std * z  # 加噪后的数据
```

**关键点**:
- `z` 是标准正态分布 `N(0, 1)`
- `std` 来自 `marginal_prob`，取决于时间步 `t`
- 当 `t = 1.0` 时，`std ≈ 1.0`（见下方计算）

### 2. 推理时的噪声初始化

**位置**: `decoder.py` 第 105 行

```python
# 推理时
xT = torch.cat([
    current_states[:, :, None],  # [B, P, 1, 4] 当前状态（固定）
    torch.randn(B, P, self._future_len, 4).to(current_states.device) * 0.5  # [B, P, T, 4] N(0, 0.25)
], dim=2).reshape(B, P, -1)
```

**关键点**:
- 直接使用 `N(0, 0.25)` 作为初始噪声（标准差 = 0.5）
- **没有**通过 `marginal_prob` 计算 `std`
- **没有**乘以 `std`

---

## 📊 理论分析

### 计算当 t=1 时的 std

使用 VP-SDE 的 `marginal_prob` 函数：

```python
# sde.py 第 100-104 行
mean_log_coeff = -0.25 * t**2 * (beta_max - beta_min) - 0.5 * beta_min * t
mean = torch.exp(mean_log_coeff) * x
std = torch.sqrt(1 - torch.exp(2. * mean_log_coeff))
```

**参数**:
- `beta_max = 20.0`
- `beta_min = 0.1`
- `t = 1.0`

**计算结果**:
```python
mean_log_coeff = -0.25 * 1.0^2 * (20.0 - 0.1) - 0.5 * 0.1 * 1.0
                = -0.25 * 19.9 - 0.05
                = -4.975 - 0.05
                = -5.025

std = sqrt(1 - exp(2 * -5.025))
    = sqrt(1 - exp(-10.05))
    = sqrt(1 - 0.000043)
    ≈ sqrt(0.999957)
    ≈ 0.999978
```

**结论**: 当 `t = 1.0` 时，`std ≈ 1.0`

---

## 🤔 为什么使用 0.5？

### 可能的原因

#### 1. **数据归一化的影响**

- 训练数据经过 `StateNormalizer` 归一化
- 归一化后的数据分布可能更小
- 使用较小的初始噪声（0.5）可能更匹配归一化后的数据尺度

#### 2. **经验性调整**

- 0.5 可能是通过实验找到的最优值
- 较小的初始噪声可能让采样更稳定
- 避免初始噪声过大导致采样不稳定

#### 3. **与训练时的差异**

**训练时**:
- 噪声通过 `marginal_prob` 的 `std` 缩放
- `std` 是时间相关的，在 `t=1` 时接近 1.0
- 但数据已经归一化，实际噪声尺度可能更小

**推理时**:
- 直接使用固定尺度的噪声（0.5）
- 简化实现，避免计算 `marginal_prob`
- 通过实验验证，0.5 的效果更好

#### 4. **DPM-Solver 的特性**

- DPM-Solver 在采样过程中会逐步去噪
- 初始噪声的精确尺度可能不那么重要
- 只要在合理范围内，DPM-Solver 都能收敛
- 0.5 可能是一个经验上更稳定的选择

---

## 🔬 实验验证

如果要验证 0.5 是否是最优值，可以尝试：

```python
# 测试不同的噪声尺度
noise_scales = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5]

for scale in noise_scales:
    xT = torch.cat([
        current_states[:, :, None],
        torch.randn(B, P, self._future_len, 4).to(device) * scale
    ], dim=2)
    
    # 运行推理，评估结果
    # 比较 ADE, FDE 等指标
```

---

## 📝 总结

**为什么乘以 0.5？**

1. **理论角度**: 当 `t=1` 时，`marginal_prob` 的 `std ≈ 1.0`，但推理时使用固定值 0.5
2. **实践角度**: 0.5 是经验性的选择，可能考虑了：
   - 归一化后的数据尺度
   - 采样稳定性
   - 与训练时的差异
3. **简化实现**: 避免在推理时计算 `marginal_prob`，直接使用固定尺度

**建议**:
- 如果模型训练良好，保持 0.5 不变
- 如果采样不稳定或效果不佳，可以尝试调整这个值
- 理论上，也可以使用 `marginal_prob_std(t=1.0)` 来计算初始噪声尺度

---

## 🔗 相关代码

- `decoder.py` 第 105 行: 推理时初始化噪声
- `loss.py` 第 33-42 行: 训练时添加噪声
- `sde.py` 第 93-105 行: `marginal_prob` 函数
- `sde.py` 第 112-116 行: `marginal_prob_std` 函数

