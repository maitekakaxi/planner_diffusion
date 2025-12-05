# 采样流程与评估代码分析

## 📋 目录
1. [评估代码情况](#评估代码情况)
2. [采样流程详解](#采样流程详解)
3. [训练 vs 推理对比](#训练-vs-推理对比)
4. [完整代码流程追踪](#完整代码流程追踪)

---

## 🔍 评估代码情况

### 原始代码库中的评估代码

**结论**: **原始 Diffusion-Planner 代码库中没有提供评估代码（ADE/FDE）**

- ✅ 有训练代码: `train_predictor.py`
- ✅ 有推理代码: `planner.py` (用于 nuPlan 仿真)
- ❌ **没有评估代码**: 没有计算 ADE/FDE 等指标的脚本

### 为什么需要自己实现？

1. **原始代码只提供仿真接口**: 
   - `planner.py` 是为 nuPlan 仿真框架设计的
   - 需要完整的 nuPlan 环境才能运行
   - 不适用于直接评估 `.npz` 数据

2. **评估需求不同**:
   - 仿真评估: 在 nuPlan 环境中运行闭环仿真
   - 指标评估: 直接计算预测轨迹与真实轨迹的误差

3. **我们创建的评估脚本**:
   - `evaluate_model.py`: 直接评估 `.npz` 数据
   - 计算 ADE, FDE, Miss Rate 等指标
   - 不需要完整的 nuPlan 环境

---

## 🎯 采样流程详解

### 关键发现：采样代码在哪里？

**采样代码位置**: `diffusion_planner/model/module/decoder.py` 的 `forward` 方法

### 完整采样流程

#### 1. **训练阶段** (Training Mode)

**代码位置**: `diffusion_planner/loss.py` → `diffusion_loss_func()`

```python
# 训练时的流程（不是采样，是加噪）
def diffusion_loss_func(...):
    # 1. 准备真实轨迹
    all_gt = torch.cat([current_states, norm(gt_future)], dim=2)  # [B, P, 1+T, 4]
    
    # 2. 随机采样时间步 t
    t = torch.rand(B) * (1 - eps) + eps  # [B] 随机时间步
    
    # 3. 根据 SDE 添加噪声
    mean, std = marginal_prob(all_gt[..., 1:, :], t)  # SDE 的边际分布
    z = torch.randn_like(gt_future)  # 噪声
    xT = mean + std * z  # 加噪后的状态
    
    # 4. 模型预测去噪结果
    merged_inputs = {
        **inputs,
        "sampled_trajectories": xT,  # 加噪后的轨迹
        "diffusion_time": t,          # 时间步
    }
    _, decoder_output = model(merged_inputs)
    score = decoder_output["score"]  # 预测的去噪结果
    
    # 5. 计算损失
    if model_type == "x_start":
        dpm_loss = torch.sum((score - all_gt[:, :, 1:, :])**2, dim=-1)
```

**特点**:
- ✅ 使用真实轨迹加噪
- ✅ 随机采样时间步 t
- ✅ 直接计算损失，不需要迭代采样

#### 2. **推理阶段** (Inference Mode)

**代码位置**: `diffusion_planner/model/module/decoder.py` → `forward()` (当 `self.training == False`)

```python
# decoder.py 第 103-144 行
if not self.training:
    # 推理模式: 从高斯噪声开始采样
    
    # 1. 初始化噪声
    # 当前状态 + 随机噪声
    xT = torch.cat([
        current_states[:, :, None],  # [B, P, 1, 4] 当前状态（固定）
        torch.randn(B, P, self._future_len, 4).to(device) * 0.5  # [B, P, T, 4] 未来轨迹的噪声
    ], dim=2).reshape(B, P, -1)  # [B, P, (1+T)*4]
    
    # 2. 定义状态约束函数（保持当前状态不变）
    def initial_state_constraint(xt, t, step):
        xt = xt.reshape(B, P, -1, 4)
        xt[:, :, 0, :] = current_states  # 固定当前状态
        return xt.reshape(B, P, -1)
    
    # 3. 调用 DPM-Solver 进行采样
    x0 = dpm_sampler(
        self.dit,  # 模型（DiT）
        xT,        # 初始噪声
        other_model_params={
            "cross_c": ego_neighbor_encoding, 
            "route_lanes": route_lanes,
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
    
    # 4. 反归一化并返回
    x0 = self._state_normalizer.inverse(x0.reshape(B, P, -1, 4))[:, :, 1:]
    return {"prediction": x0}
```

**关键点**:
- ✅ 从高斯噪声 `xT` 开始
- ✅ 使用 DPM-Solver 迭代去噪
- ✅ 保持当前状态不变（约束）

#### 3. **DPM-Solver 采样细节**

**代码位置**: `diffusion_planner/model/diffusion_utils/sampling.py` → `dpm_sampler()`

```python
def dpm_sampler(model, x_T, ...):
    with torch.no_grad():
        # 1. 创建噪声调度
        noise_schedule = dpm.NoiseScheduleVP(schedule='linear')
        
        # 2. 包装模型函数
        model_fn = dpm.model_wrapper(
            model,
            noise_schedule,
            model_type=model.model_type,  # "x_start"
            model_kwargs=other_model_params,
            ...
        )
        
        # 3. 创建 DPM-Solver
        dpm_solver = dpm.DPM_Solver(
            model_fn, 
            noise_schedule, 
            algorithm_type="dpmsolver++"
        )
        
        # 4. 执行采样（迭代去噪）
        sample_dpm = dpm_solver.sample(
            x_T,                    # 初始噪声
            steps=diffusion_steps,  # 采样步数（默认10）
            order=2,                # 求解器阶数
            skip_type="logSNR",     # 时间步调度方式
            method="multistep",      # 多步方法
            denoise_to_zero=True,    # 去噪到 t=0
        )
    
    return sample_dpm  # 去噪后的轨迹
```

**DPM-Solver 工作原理**:
1. 从 `t=T` (最大噪声) 开始
2. 逐步去噪到 `t=0` (无噪声)
3. 每一步调用模型预测 `x_0` 或 `score`
4. 使用数值求解器更新 `x_t`

---

## 🔄 训练 vs 推理对比

### 训练阶段流程

```
真实轨迹 (Ground Truth)
    ↓
随机采样时间步 t ~ U(ε, 1)
    ↓
根据 SDE 添加噪声: x_t = mean(t) + std(t) * z
    ↓
模型预测: score = model(x_t, t, context)
    ↓
计算损失: L = ||score - x_0_gt||²
    ↓
反向传播更新参数
```

**特点**:
- 使用真实轨迹
- 随机时间步
- 单次前向传播
- 不需要迭代

### 推理阶段流程

```
高斯噪声 x_T ~ N(0, I)
    ↓
DPM-Solver 迭代去噪:
    for step in range(steps):
        t = get_time_step(step)
        x_0_pred = model(x_t, t, context)
        x_{t-1} = dpm_solver_update(x_t, x_0_pred, t)
    ↓
最终轨迹 x_0
```

**特点**:
- 从纯噪声开始
- 固定时间步序列
- 多次迭代去噪
- 需要 DPM-Solver

---

## 📊 完整代码流程追踪

### 推理时的完整调用链

```
1. planner.py::compute_planner_trajectory()
   ↓
2. planner.py::planner_input_to_model_inputs()
   ↓ 转换输入格式
3. model(inputs)  # Diffusion_Planner.forward()
   ↓
4. encoder(inputs)  # Encoder 编码
   ↓ 返回 encoder_outputs
5. decoder(encoder_outputs, inputs)  # Decoder 解码
   ↓
6. decoder.py::forward() (self.training == False)
   ↓
7. 初始化噪声: xT = [current_state, random_noise]
   ↓
8. dpm_sampler(self.dit, xT, ...)
   ↓
9. sampling.py::dpm_sampler()
   ↓
10. dpm_solver_pytorch.py::DPM_Solver.sample()
    ↓
11. 迭代去噪 (steps=10):
    for step in range(10):
        t = get_time_step(step)
        x_0_pred = self.dit(x_t, t, context)
        x_{t-1} = solver_update(x_t, x_0_pred, t)
    ↓
12. 返回 x_0 (去噪后的轨迹)
    ↓
13. 反归一化: state_normalizer.inverse(x_0)
    ↓
14. 返回 {"prediction": x_0}
```

### 关键代码位置

| 功能 | 文件 | 行数 |
|------|------|------|
| **推理入口** | `planner.py` | 117-130 |
| **Decoder 推理** | `decoder.py` | 103-144 |
| **采样函数** | `sampling.py` | 6-47 |
| **DPM-Solver** | `dpm_solver_pytorch.py` | 1047-1245 |
| **模型调用** | `decoder.py` | 112-139 |
| **DiT 前向** | `decoder.py` (DiT) | 212-244 |

---

## 🎓 关键理解点

### 1. 为什么训练时不需要采样？

**答案**: 训练时使用**真实轨迹加噪**，直接计算损失：
- 不需要从噪声生成轨迹
- 只需要学习去噪能力
- 使用随机时间步，提高泛化能力

### 2. 为什么推理时需要采样？

**答案**: 推理时没有真实轨迹，需要**从噪声生成**：
- 从高斯噪声开始
- 逐步去噪生成轨迹
- 使用 DPM-Solver 高效采样

### 3. DPM-Solver 的作用？

**答案**: DPM-Solver 是**快速采样算法**：
- 传统 DDPM 需要 1000 步
- DPM-Solver 只需 10-20 步
- 使用数值求解器加速

### 4. 状态约束的作用？

**答案**: `initial_state_constraint` 确保**当前状态不变**：
- 推理时，当前状态是已知的
- 只需要生成未来轨迹
- 约束函数在每一步保持当前状态固定

---

## 📝 总结

### 评估代码
- ❌ 原始代码库**没有**提供评估代码
- ✅ 需要自己实现 ADE/FDE 计算
- ✅ 我们已创建 `evaluate_model.py`

### 采样流程
- ✅ **训练时**: 真实轨迹加噪 → 模型预测 → 计算损失
- ✅ **推理时**: 高斯噪声 → DPM-Solver 迭代去噪 → 生成轨迹
- ✅ **采样代码**: `decoder.py` (推理模式) → `dpm_sampler()` → `DPM_Solver.sample()`

### 关键文件
1. **训练损失**: `loss.py` → `diffusion_loss_func()`
2. **推理采样**: `decoder.py` → `forward()` (推理模式)
3. **采样器**: `sampling.py` → `dpm_sampler()`
4. **求解器**: `dpm_solver_pytorch.py` → `DPM_Solver.sample()`

---

## 🔗 相关文档

- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)
- [评估指南](./EVALUATION_GUIDE.md)
- [训练日志指南](./TRAINING_LOGS_GUIDE.md)

