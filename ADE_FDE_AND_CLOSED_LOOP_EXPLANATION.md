# ADE/FDE 时间设置与闭环测试详解

## 📋 目录
1. [ADE/FDE 时间设置问题](#adefde-时间设置问题)
2. [闭环测试脚本工作原理](#闭环测试脚本工作原理)

---

## 🎯 ADE/FDE 时间设置问题

### 问题 1: 是否需要设置时间（如 8 秒）？

**答案**: **是的，需要设置时间范围，但当前代码实现是计算全部时间步**

### 时间设置的作用

根据 nuPlan 的标准评估方法：

1. **Comparison Horizon（比较时间范围）**:
   - 用于评估模型在不同时间范围内的预测准确性
   - 常见设置: `[3, 5, 8]` 秒
   - 意义: 评估短期（3s）、中期（5s）、长期（8s）的预测能力

2. **为什么需要多个时间范围？**:
   - **短期预测** (3s): 评估紧急情况下的反应能力
   - **中期预测** (5s): 评估一般驾驶场景的准确性
   - **长期预测** (8s): 评估长期规划能力

3. **标准评估方法**:
   ```
   在每个采样时间点 t:
     - 比较预测轨迹和真实轨迹在 [t, t+horizon] 范围内的误差
     - 计算该范围内的 ADE 和 FDE
     - 对多个 horizon (3s, 5s, 8s) 分别计算
   ```

### 当前代码的设置

#### 1. 训练/模型配置

**位置**: `train_predictor.py` 和 `args.json`

```python
# train_predictor.py 第 41 行
parser.add_argument('--future_len', type=int, default=80)

# 实际配置
future_len = 80  # 时间步数
```

**对应关系**:
- `future_len = 80` (时间步数)
- `future_time_horizon = 8` 秒 (时间范围)
- 时间步长 = 8秒 / 80步 = **0.1秒/步**

**验证**: `data_processor.py` 第 25-26 行
```python
self.future_time_horizon = 8 # [seconds]
self.num_future_poses = 10 * self.future_time_horizon  # 80
# 10 Hz 采样率，所以 8秒 = 80步
```

#### 2. 当前评估代码的实现

**位置**: `evaluate_model.py` 第 22-57 行

```python
def compute_metrics(predictions, targets, miss_threshold=2.0):
    # predictions: [B, T, 4]  # T = 80 (全部时间步)
    # targets: [B, T, 4]
    
    distances = torch.norm(pred_xy - target_xy, dim=-1)  # [B, T]
    
    # ADE: 所有时间步的平均距离
    ade = distances.mean().item()  # 计算全部 80 步的平均
    
    # FDE: 最后一个时间步的距离
    fde = distances[:, -1].mean().item()  # 第 80 步（8秒时）的距离
```

**当前实现的问题**:
- ✅ 计算了全部 80 步（8秒）的 ADE
- ✅ FDE 是 8 秒时的误差
- ❌ **没有按不同时间范围（3s, 5s, 8s）分别计算**
- ❌ **没有在每个采样时间点进行评估**

#### 3. nuPlan 标准评估方法

根据 `nuplan-devkit/docs/metrics_description.md`:

```
标准评估流程:
1. 在每个采样时间点 t (1Hz 采样):
   - 获取从 t 开始的预测轨迹和真实轨迹
   - 对每个 comparison_horizon (3s, 5s, 8s):
     - 计算 [t, t+horizon] 范围内的 ADE
     - 计算 t+horizon 时刻的 FDE
2. 对所有采样时间点求平均
```

**关键参数**:
- `comparison_frequency = 1Hz`: 每秒采样一次
- `comparison_horizon = [3, 5, 8]s`: 多个时间范围
- `minimum_planning_horizon = 6s`: 最小规划范围

### 如何改进评估代码？

可以修改 `evaluate_model.py` 来支持多时间范围评估：

```python
def compute_metrics_with_horizons(predictions, targets, horizons=[3, 5, 8], dt=0.1):
    """
    按不同时间范围计算 ADE/FDE
    
    Args:
        predictions: [B, T, 4]  # T = 80 (8秒)
        targets: [B, T, 4]
        horizons: [3, 5, 8] 秒
        dt: 时间步长 (0.1秒)
    """
    results = {}
    
    for horizon in horizons:
        # 计算对应的时间步数
        horizon_steps = int(horizon / dt)  # 3s=30步, 5s=50步, 8s=80步
        
        # 只取前 horizon_steps 步
        pred_h = predictions[:, :horizon_steps, :]
        target_h = targets[:, :horizon_steps, :]
        
        # 计算该范围内的 ADE 和 FDE
        distances = torch.norm(pred_h[..., :2] - target_h[..., :2], dim=-1)
        ade = distances.mean().item()
        fde = distances[:, -1].mean().item()
        
        results[f'ADE_{horizon}s'] = ade
        results[f'FDE_{horizon}s'] = fde
    
    return results
```

---

## 🔄 闭环测试脚本工作原理

### 脚本位置

**文件**: `/mnt/workspace/Diffusion-Planner/sim_diffusion_planner_runner.sh`

### 完整工作流程

```
┌─────────────────────────────────────────────────────────────┐
│ 1. 脚本执行                                                  │
│    bash sim_diffusion_planner_runner.sh                     │
│    ↓                                                         │
│ 2. 设置环境变量和参数                                        │
│    - NUPLAN_DEVKIT_ROOT                                     │
│    - NUPLAN_DATA_ROOT                                       │
│    - SPLIT (val14/test14-random/test14-hard)                │
│    - CHALLENGE (closed_loop_nonreactive/reactive)          │
│    ↓                                                         │
│ 3. 调用 nuPlan 仿真框架                                      │
│    python run_simulation.py                                  │
│    +simulation=$CHALLENGE                                   │
│    planner=diffusion_planner                                │
│    planner.diffusion_planner.ckpt_path=$CKPT_FILE           │
│    scenario_filter=$SPLIT                                   │
│    ↓                                                         │
│ 4. nuPlan 框架初始化                                        │
│    run_simulation.py::run_simulation()                      │
│    ↓                                                         │
│ 5. 构建仿真环境 (simulation_builder.py)                     │
│    build_simulations()                                      │
│    ├── 加载场景 (scenarios)                                 │
│    ├── 构建 Planner (build_planners)                        │
│    │   └── DiffusionPlanner.initialize()                   │
│    │       - 加载模型检查点                                  │
│    │       - model.eval()                                    │
│    ├── 构建 Ego Controller                                  │
│    ├── 构建 Observation (感知)                               │
│    └── 构建 Metric Engine (指标计算)                        │
│    ↓                                                         │
│ 6. 运行仿真循环                                             │
│    for scenario in scenarios:                               │
│        simulation = Simulation(...)                         │
│        runner = SimulationRunner(simulation, planner)       │
│        runner.run()                                         │
│        ↓                                                     │
│        对每个时间步:                                         │
│        ├── 获取当前状态 (observation)                       │
│        ├── 调用 planner.compute_planner_trajectory()        │
│        │   └── DiffusionPlanner.compute_planner_trajectory()│
│        │       ├── planner_input_to_model_inputs()          │
│        │       ├── model(inputs) → 自动采样                 │
│        │       └── outputs_to_trajectory()                  │
│        ├── ego_controller.execute() → 执行轨迹                │
│        ├── 更新状态                                          │
│        └── 计算指标 (MetricCallback)                         │
│    ↓                                                         │
│ 7. 保存结果                                                  │
│    - 仿真日志                                                │
│    - 指标结果                                                │
└─────────────────────────────────────────────────────────────┘
```

### 详细步骤解析

#### 步骤 1: 脚本配置

```bash
# sim_diffusion_planner_runner.sh
SPLIT="val14"  # 数据集分割
CHALLENGE="closed_loop_nonreactive_agents"  # 挑战类型
CKPT_FILE=./checkpoints/model.pth  # 模型检查点
ARGS_FILE=./checkpoints/args.json  # 训练参数
```

#### 步骤 2: 调用 nuPlan 仿真

```bash
python $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py \
    +simulation=$CHALLENGE \
    planner=diffusion_planner \
    planner.diffusion_planner.ckpt_path=$CKPT_FILE \
    scenario_filter=$SPLIT
```

**关键参数**:
- `+simulation=$CHALLENGE`: 仿真类型（闭环非反应/反应式）
- `planner=diffusion_planner`: 使用 Diffusion-Planner
- `planner.diffusion_planner.ckpt_path`: 模型检查点路径
- `scenario_filter=$SPLIT`: 场景过滤（val14/test14等）

#### 步骤 3: nuPlan 框架初始化

**位置**: `nuplan/planning/script/run_simulation.py`

```python
def run_simulation(cfg, planners=None):
    # 1. 构建仿真回调
    callbacks = build_simulation_callbacks(cfg, ...)
    
    # 2. 构建仿真环境
    runners = build_simulations(
        cfg=cfg,
        callbacks=callbacks,
        ...
    )
    
    # 3. 运行仿真
    run_runners(runners=runners, ...)
```

#### 步骤 4: 构建仿真环境

**位置**: `nuplan/planning/script/builders/simulation_builder.py`

```python
def build_simulations(cfg, ...):
    # 1. 获取场景
    scenarios = scenario_filter.get_scenarios()
    
    # 2. 为每个场景构建仿真
    for scenario in scenarios:
        # 2.1 构建 Planner
        planners = build_planners(cfg.planner, scenario)
        # → 创建 DiffusionPlanner 实例
        # → 调用 DiffusionPlanner.initialize()
        # → 加载模型检查点
        
        # 2.2 构建 Ego Controller
        ego_controller = instantiate(cfg.ego_controller, ...)
        
        # 2.3 构建 Observation (感知)
        observations = build_observations(cfg.observation, ...)
        
        # 2.4 构建 Metric Engine
        metric_engine = build_metrics_engines(...)
        
        # 2.5 创建 Simulation
        simulation = Simulation(
            simulation_setup=SimulationSetup(...),
            callback=MultiCallback([...]),
            ...
        )
        
        # 2.6 创建 Runner
        runners.append(SimulationRunner(simulation, planner))
```

#### 步骤 5: Planner 初始化

**位置**: `diffusion_planner/planner/planner.py` 第 75-98 行

```python
def initialize(self, initialization: PlannerInitialization):
    # 1. 保存地图和路径信息
    self._map_api = initialization.map_api
    self._route_roadblock_ids = initialization.route_roadblock_ids
    
    # 2. 加载模型检查点
    if self._ckpt_path is not None:
        state_dict = torch.load(self._ckpt_path, ...)
        if self._ema_enabled:
            state_dict = state_dict['ema_state_dict']
        self._planner.load_state_dict(model_state_dict)
    
    # 3. 设置为推理模式
    self._planner.eval()
    self._planner = self._planner.to(self._device)
```

#### 步骤 6: 仿真循环（核心）

**位置**: nuPlan 的 `Simulation` 类

```python
# 伪代码展示仿真循环
for time_step in scenario.time_steps:
    # 1. 获取当前观察
    observation = observations.get_observation(time_step)
    
    # 2. 构建 PlannerInput
    planner_input = PlannerInput(
        iteration=time_step,
        history=simulation_history,
        traffic_light_data=traffic_lights,
        route_roadblock_ids=route_ids
    )
    
    # 3. 调用 Planner 生成轨迹
    trajectory = planner.compute_planner_trajectory(planner_input)
    # → DiffusionPlanner.compute_planner_trajectory()
    #   → planner_input_to_model_inputs()  # 转换输入
    #   → model(inputs)  # 自动采样生成轨迹
    #   → outputs_to_trajectory()  # 转换输出
    
    # 4. Ego Controller 执行轨迹
    ego_action = ego_controller.get_action(trajectory, ...)
    
    # 5. 更新仿真状态
    simulation.update(ego_action, observation)
    
    # 6. 计算指标（通过 MetricCallback）
    callbacks.on_step_end(simulation, ...)
    
    # 7. 检查终止条件
    if simulation.is_done():
        break
```

#### 步骤 7: Planner 的轨迹生成

**位置**: `diffusion_planner/planner/planner.py` 第 117-130 行

```python
def compute_planner_trajectory(self, current_input: PlannerInput):
    # 1. 转换输入格式
    inputs = self.planner_input_to_model_inputs(current_input)
    # → 将 nuPlan 格式转换为模型输入格式
    # → 处理历史轨迹、地图、交通灯等
    
    # 2. 归一化
    inputs = self.observation_normalizer(inputs)
    
    # 3. 模型推理（自动触发采样）
    _, outputs = self._planner(inputs)
    # → encoder → decoder → 自动采样 → prediction
    
    # 4. 转换输出为 nuPlan 轨迹格式
    trajectory = InterpolatedTrajectory(
        trajectory=self.outputs_to_trajectory(
            outputs, 
            current_input.history.ego_states
        )
    )
    
    return trajectory
```

### 闭环测试的关键特点

1. **实时性**:
   - 每个时间步（通常 0.1秒）调用一次 planner
   - Planner 必须快速生成轨迹（< 100ms）

2. **状态反馈**:
   - 使用实际执行后的状态作为下一帧的输入
   - 形成闭环：规划 → 执行 → 观察 → 规划

3. **指标计算**:
   - 实时计算碰撞、偏离车道等指标
   - 记录整个场景的仿真结果

4. **挑战类型**:
   - **nonreactive**: 其他车辆不响应 ego 的行为
   - **reactive**: 其他车辆会响应 ego 的行为（更真实）

---

## 📊 总结

### ADE/FDE 时间设置

| 项目 | 当前实现 | 标准实现 | 说明 |
|------|---------|---------|------|
| **时间范围** | 8秒（全部） | 3s, 5s, 8s | 应支持多时间范围 |
| **采样频率** | 10Hz (全部步) | 1Hz (采样点) | 标准方法在每个采样点评估 |
| **计算方式** | 全部时间步平均 | 按 horizon 分别计算 | 需要改进 |

**当前设置**:
- `future_len = 80` 步
- `future_time_horizon = 8` 秒
- 时间步长 = 0.1秒

**建议改进**:
- 支持多时间范围评估（3s, 5s, 8s）
- 在每个采样时间点评估（1Hz）
- 计算不同 horizon 的 ADE/FDE

### 闭环测试流程

1. **脚本**: `sim_diffusion_planner_runner.sh` → 调用 nuPlan 框架
2. **框架**: `run_simulation.py` → 构建仿真环境
3. **仿真**: 每个时间步调用 `planner.compute_planner_trajectory()`
4. **Planner**: 自动采样生成轨迹 → 返回给仿真
5. **执行**: Ego Controller 执行轨迹 → 更新状态
6. **指标**: Metric Engine 计算实时指标

**关键**: 闭环测试是**实时、迭代**的过程，每个时间步都需要快速生成轨迹。

---

## 🔗 相关文档

- [完整流程指南](./COMPLETE_WORKFLOW_GUIDE.md)
- [评估指南](./EVALUATION_GUIDE.md)
- [模型架构分析](./MODEL_ARCHITECTURE_ANALYSIS.md)

