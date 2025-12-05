# 推理与采样执行流程说明

## 📋 核心要点

**重要**: 采样是**自动触发**的，不需要单独执行采样脚本！

当模型处于 `eval()` 模式并调用 `model(inputs)` 时，采样会自动在 `decoder.py` 中执行。

---

## 🔄 完整执行流程

### 场景 1: 评估模型（计算 ADE/FDE）

**执行文件**: `evaluate_model.py`

**流程**:
```
1. 执行: python evaluate_model.py --checkpoint ... --args_file ...
   ↓
2. 加载模型和检查点
   ↓
3. 设置模型为 eval 模式: model.eval()
   ↓
4. 对每个 batch:
   a) 准备输入数据
   b) 调用: _, outputs = model(inputs)
      ↓
   c) 自动触发采样流程:
      - encoder(inputs) → 编码
      - decoder(encoder_outputs, inputs) → 解码
      - 在 decoder.py 中检测到 self.training == False
      - 自动执行采样: dpm_sampler(...)
      - 返回预测轨迹
   ↓
5. 计算指标 (ADE, FDE, Miss Rate)
   ↓
6. 保存结果
```

**关键点**:
- ✅ 采样是**自动的**，在 `decoder.py::forward()` 中
- ✅ 不需要手动调用采样函数
- ✅ 只需调用 `model(inputs)` 即可

---

### 场景 2: nuPlan 仿真（闭环测试）

**执行文件**: `sim_diffusion_planner_runner.sh`

**流程**:
```
1. 执行: bash sim_diffusion_planner_runner.sh
   ↓
2. 调用 nuPlan 的 run_simulation.py
   ↓
3. nuPlan 框架创建 DiffusionPlanner 实例
   ↓
4. 对每个时间步:
   a) nuPlan 调用: planner.compute_planner_trajectory(planner_input)
      ↓
   b) planner.py::compute_planner_trajectory()
      - 转换输入格式
      - 调用: _, outputs = self._planner(inputs)
         ↓
      c) 自动触发采样（同上）
         - encoder → decoder → 采样
      ↓
   d) 转换输出为 nuPlan 轨迹格式
   ↓
5. 运行闭环仿真
   ↓
6. 计算仿真指标
```

**关键点**:
- ✅ 采样同样是**自动的**
- ✅ 通过 `planner.py` 接口调用
- ✅ 用于完整的 nuPlan 仿真环境

---

### 场景 3: 自定义推理脚本

如果你想自己写推理脚本，流程如下：

```python
# 1. 加载模型
model = Diffusion_Planner(config)
model.load_state_dict(checkpoint['model'])
model.eval()  # 关键：设置为 eval 模式
model = model.to(device)

# 2. 准备输入
inputs = {
    'ego_current_state': ...,
    'neighbor_agents_past': ...,
    'lanes': ...,
    'route_lanes': ...,
    ...
}
inputs = observation_normalizer(inputs)

# 3. 推理（自动触发采样）
with torch.no_grad():
    _, outputs = model(inputs)  # 这里会自动采样！
    predictions = outputs['prediction']  # [B, P, T, 4]

# 4. 后处理
predictions = state_normalizer.inverse(predictions)
```

**关键点**:
- ✅ 必须调用 `model.eval()` 才能触发采样
- ✅ 调用 `model(inputs)` 时自动采样
- ✅ 不需要手动调用 `dpm_sampler()`

---

## 🎯 采样触发的条件

采样在以下条件下**自动触发**:

1. **模型处于 eval 模式**: `model.eval()` 或 `model.training == False`
2. **调用模型前向**: `model(inputs)` 或 `decoder(encoder_outputs, inputs)`
3. **Decoder 检测**: `decoder.py::forward()` 中 `if not self.training:`

**代码位置**: `diffusion_planner/model/module/decoder.py` 第 103 行

```python
if self.training:
    # 训练模式：使用真实轨迹加噪
    ...
else:
    # 推理模式：自动触发采样
    xT = ...  # 初始化噪声
    x0 = dpm_sampler(...)  # 自动采样
    return {"prediction": x0}
```

---

## 📊 执行文件总结

| 场景 | 执行文件 | 采样触发方式 |
|------|----------|-------------|
| **评估模型** | `evaluate_model.py` | 自动（model.eval() + model()） |
| **nuPlan 仿真** | `sim_diffusion_planner_runner.sh` | 自动（通过 planner.py） |
| **训练模型** | `train_predictor.py` 或 `torch_run.sh` | 不采样（使用真实轨迹） |
| **自定义推理** | 自己写脚本 | 自动（model.eval() + model()） |

---

## 🔍 采样流程详解

### 当调用 `model(inputs)` 时发生了什么？

```
1. Diffusion_Planner.forward(inputs)
   ↓
2. encoder_outputs = self.encoder(inputs)
   ↓
3. decoder_outputs = self.decoder(encoder_outputs, inputs)
   ↓
4. Decoder.forward(encoder_outputs, inputs)
   ↓
5. 检查: if not self.training:  # 推理模式
   ↓
6. 初始化噪声:
   xT = [current_state, random_noise]
   ↓
7. 调用采样器:
   x0 = dpm_sampler(
       self.dit,      # DiT 模型
       xT,            # 初始噪声
       ...            # 其他参数
   )
   ↓
8. DPM-Solver 迭代去噪 (10步):
   for step in range(10):
       t = get_time_step(step)
       x_0_pred = self.dit(x_t, t, context)
       x_{t-1} = solver_update(x_t, x_0_pred, t)
   ↓
9. 返回去噪后的轨迹: x0
   ↓
10. 反归一化: state_normalizer.inverse(x0)
    ↓
11. 返回: {"prediction": x0}
```

---

## 📝 关键理解

### 1. 为什么不需要单独执行采样？

**答案**: 采样是模型推理的**一部分**，不是独立流程：
- 训练时：使用真实轨迹，不需要采样
- 推理时：自动从噪声采样生成轨迹
- 采样代码已经集成在 `decoder.py` 中

### 2. 如何控制采样？

**答案**: 通过模型状态控制：
- `model.train()` → 训练模式，不采样
- `model.eval()` → 推理模式，自动采样

### 3. 采样参数在哪里设置？

**答案**: 在 `decoder.py` 的 `dpm_sampler()` 调用中：
- `diffusion_steps=10` (默认，在 `sampling.py` 中)
- `order=2` (DPM-Solver 阶数)
- `method="multistep"` (采样方法)

### 4. 可以修改采样参数吗？

**答案**: 可以，但需要修改 `decoder.py` 中的 `dpm_sampler()` 调用：
- 修改 `diffusion_steps` 改变采样步数
- 修改 `order` 改变求解器阶数
- 修改 `method` 改变采样方法

---

## 🎓 总结

### 执行流程

1. **训练阶段**:
   ```bash
   bash torch_run.sh  # 或 python train_predictor.py
   ```
   - 不涉及采样
   - 使用真实轨迹加噪训练

2. **评估阶段**:
   ```bash
   python evaluate_model.py --checkpoint ... --args_file ...
   ```
   - **自动触发采样**
   - 计算 ADE/FDE 等指标

3. **仿真阶段**:
   ```bash
   bash sim_diffusion_planner_runner.sh
   ```
   - **自动触发采样**
   - 在 nuPlan 环境中运行

### 核心要点

- ✅ **采样是自动的**，不需要单独执行
- ✅ 只需调用 `model.eval()` + `model(inputs)`
- ✅ 采样代码在 `decoder.py` 中自动执行
- ✅ 不需要手动调用 `dpm_sampler()`

---

## 🔗 相关文档

- [采样与评估分析](./SAMPLING_AND_EVALUATION_ANALYSIS.md)
- [评估指南](./EVALUATION_GUIDE.md)
- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)

