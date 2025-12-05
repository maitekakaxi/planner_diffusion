# sim_diffusion_planner_runner.sh 执行流程详细分析

## 📋 脚本概览

`sim_diffusion_planner_runner.sh` 是一个 Bash 脚本，用于启动 nuPlan 闭环仿真测试。它通过 Hydra 配置框架调用 nuPlan 的 `run_simulation.py`，在仿真环境中运行 Diffusion-Planner 模型。

---

## 🔄 完整执行流程

### 阶段 1: 脚本初始化（第 1-25 行）

```bash
# 1. 设置 GPU 可见性
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```
**作用**: 指定哪些 GPU 可用于仿真。脚本使用 8 个 GPU（0-7）。

```bash
# 2. 启用 Hydra 完整错误信息
export HYDRA_FULL_ERROR=1
```
**作用**: 当 Hydra 配置出错时显示完整的错误堆栈，便于调试。

```bash
# 3. 设置 nuPlan 环境变量（需要用户配置）
export NUPLAN_DEVKIT_ROOT="REPLACE_WITH_NUPLAN_DEVIKIT_DIR"
export NUPLAN_DATA_ROOT="REPLACE_WITH_DATA_DIR"
export NUPLAN_MAPS_ROOT="REPLACE_WITH_MAPS_DIR"
export NUPLAN_EXP_ROOT="REPLACE_WITH_EXP_DIR"
```
**作用**: 
- `NUPLAN_DEVKIT_ROOT`: nuPlan 框架代码路径
- `NUPLAN_DATA_ROOT`: 数据集根目录
- `NUPLAN_MAPS_ROOT`: 地图文件路径
- `NUPLAN_EXP_ROOT`: 实验结果输出路径

```bash
# 4. 设置数据集分割
SPLIT="REPLACE_WITH_SPLIT"  # "val14", "test14-random", "test14-hard"
```
**作用**: 指定使用哪个数据集分割进行测试。

```bash
# 5. 设置挑战类型
CHALLENGE="REPLACE_WITH_CHALLENGE"  # "closed_loop_nonreactive_agents" 或 "closed_loop_reactive_agents"
```
**作用**: 
- `closed_loop_nonreactive_agents`: 其他车辆不响应 ego（静态环境）
- `closed_loop_reactive_agents`: 其他车辆会响应 ego（动态交互）

---

### 阶段 2: 模型配置（第 27-39 行）

```bash
# 6. 设置实验分支名称
BRANCH_NAME=diffusion_planner_release
```
**作用**: 用于组织实验结果目录结构。

```bash
# 7. 设置模型文件路径
ARGS_FILE=./checkpoints/args.json
CKPT_FILE=./checkpoints/model.pth
```
**作用**: 
- `ARGS_FILE`: 训练时保存的参数配置文件（包含模型配置、归一化参数等）
- `CKPT_FILE`: 模型权重检查点文件

```bash
# 8. 根据 SPLIT 选择场景构建器
if [ "$SPLIT" == "val14" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi
```
**作用**: 
- `val14` 使用标准的 nuPlan 场景构建器
- 测试集（`test14-*`）使用挑战场景构建器

```bash
# 9. 提取文件名（用于实验标识）
FILENAME=$(basename "$CKPT_FILE")
FILENAME_WITHOUT_EXTENSION="${FILENAME%.*}"
```
**作用**: 从检查点文件名提取名称（不含扩展名），用于生成唯一的实验 ID。

---

### 阶段 3: 调用 nuPlan 仿真（第 41-57 行）

```bash
PLANNER=diffusion_planner

python $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py \
    +simulation=$CHALLENGE \
    planner=$PLANNER \
    planner.diffusion_planner.config.args_file=$ARGS_FILE \
    planner.diffusion_planner.ckpt_path=$CKPT_FILE \
    scenario_builder=$SCENARIO_BUILDER \
    scenario_filter=$SPLIT \
    experiment_uid=$PLANNER/$SPLIT/$BRANCH_NAME/${FILENAME_WITHOUT_EXTENSION}_$(date "+%Y-%m-%d-%H-%M-%S") \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=128 \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation=0.15 \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[pkg://diffusion_planner.config.scenario_filter, pkg://diffusion_planner.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"
```

#### 参数详解

**1. `+simulation=$CHALLENGE`**
- **Hydra 语法**: `+` 表示添加新配置组
- **作用**: 选择仿真类型配置（`closed_loop_nonreactive_agents` 或 `closed_loop_reactive_agents`）
- **对应文件**: `nuplan/planning/script/config/simulation/closed_loop_nonreactive_agents.yaml`

**2. `planner=$PLANNER`**
- **作用**: 指定使用的规划器为 `diffusion_planner`
- **对应配置**: `diffusion_planner/config/planner/diffusion_planner.yaml`

**3. `planner.diffusion_planner.config.args_file=$ARGS_FILE`**
- **Hydra 语法**: 点号表示嵌套配置覆盖
- **作用**: 将训练参数文件路径传递给 DiffusionPlanner 的配置
- **在代码中**: `Config.from_json(args_file)` 加载配置

**4. `planner.diffusion_planner.ckpt_path=$CKPT_FILE`**
- **作用**: 指定模型检查点路径
- **在代码中**: `DiffusionPlanner.__init__(ckpt_path=...)` 加载模型权重

**5. `scenario_builder=$SCENARIO_BUILDER`**
- **作用**: 选择场景构建器（`nuplan` 或 `nuplan_challenge`）
- **功能**: 从数据集中加载场景

**6. `scenario_filter=$SPLIT`**
- **作用**: 过滤场景，只使用指定的数据集分割
- **对应文件**: `diffusion_planner/config/scenario_filter/val14.yaml` 等

**7. `experiment_uid=...`**
- **格式**: `diffusion_planner/val14/diffusion_planner_release/model_2025-11-25-16-30-00`
- **作用**: 唯一标识本次实验，结果保存在 `$NUPLAN_EXP_ROOT/.../experiment_uid/` 目录

**8. `worker=ray_distributed`**
- **作用**: 使用 Ray 进行分布式并行处理
- **优势**: 可以并行运行多个场景的仿真

**9. `worker.threads_per_node=128`**
- **作用**: 每个节点使用 128 个线程
- **影响**: 控制并行度，影响仿真速度

**10. `number_of_gpus_allocated_per_simulation=0.15`**
- **作用**: 每个仿真分配 0.15 个 GPU（约 6-7 个仿真共享一个 GPU）
- **影响**: 控制 GPU 资源使用，允许并行运行多个仿真

**11. `hydra.searchpath=...`**
- **作用**: 指定 Hydra 配置文件的搜索路径
- **包含**:
  - `diffusion_planner.config.scenario_filter`: 场景过滤配置
  - `diffusion_planner.config`: Diffusion-Planner 配置
  - `nuplan.planning.script.config.common`: nuPlan 通用配置
  - `nuplan.planning.script.experiments`: 实验配置

---

## 🔍 深入执行流程

### 步骤 1: Hydra 配置解析

```
run_simulation.py (main函数)
  ↓
@hydra.main(config_path=..., config_name=...)
  ↓
解析命令行参数（通过 Hydra）
  ↓
合并配置:
  - 默认配置 (default_simulation.yaml)
  - 仿真类型配置 (+simulation=$CHALLENGE)
  - 命令行覆盖参数
  ↓
生成最终配置对象 (DictConfig)
```

### 步骤 2: 构建仿真环境

```
run_simulation(cfg)
  ↓
set_up_common_builder(cfg)
  ├── 创建输出目录
  ├── 初始化 Worker (Ray)
  └── 设置 Profiler
  ↓
build_simulation_callbacks(cfg)
  ├── 构建指标计算回调
  ├── 构建日志回调
  └── 构建可视化回调
  ↓
build_simulations(cfg, callbacks, ...)
  ├── 加载场景 (scenarios)
  │   └── 根据 scenario_filter 过滤
  ├── 构建 Planner
  │   └── DiffusionPlanner.initialize()
  │       ├── 加载模型检查点
  │       ├── 加载 args.json 配置
  │       └── model.eval()
  ├── 构建 Ego Controller
  ├── 构建 Observation
  └── 创建 SimulationRunner 列表
```

### 步骤 3: 运行仿真循环

```
run_runners(runners, ...)
  ↓
对每个场景 (scenario):
  ↓
创建 Simulation 对象
  ├── 初始化状态
  ├── 设置 Planner
  └── 设置 Controller
  ↓
SimulationRunner.run()
  ↓
while not simulation.is_done():
    ├── 获取当前观察 (observation)
    │   └── 包含: ego状态、邻居车辆、地图、交通灯等
    ├── 调用 planner.compute_planner_trajectory(planner_input)
    │   └── DiffusionPlanner.compute_planner_trajectory()
    │       ├── planner_input_to_model_inputs()
    │       │   └── DataProcessor.observation_adapter()
    │       │       └── 转换为模型输入格式
    │       ├── observation_normalizer(inputs)
    │       ├── model(inputs) → 自动采样
    │       │   └── encoder → decoder → DPM-Solver 采样
    │       └── outputs_to_trajectory()
    │           └── 转换为 nuPlan 轨迹格式
    ├── ego_controller.execute(trajectory)
    │   └── 执行轨迹，更新 ego 状态
    ├── simulation.update(ego_action, observation)
    │   └── 更新仿真状态
    └── callbacks.on_step_end()
        └── 计算指标（碰撞、舒适度等）
  ↓
callbacks.on_simulation_end()
  └── 保存仿真结果
```

### 步骤 4: DiffusionPlanner 内部流程

```
DiffusionPlanner.compute_planner_trajectory(planner_input)
  ↓
1. planner_input_to_model_inputs(planner_input)
   ├── 提取历史轨迹 (history.ego_states)
   ├── 提取邻居车辆 (history.tracked_objects)
   ├── 提取地图信息 (map_api, route_roadblock_ids)
   └── DataProcessor.observation_adapter()
       └── 转换为模型输入格式:
           - ego_current_state: [1, 3]
           - neighbor_agents_past: [1, N, T, 3]
           - lanes: [1, M, L, 3]
           - ...
  ↓
2. observation_normalizer(inputs)
   └── 归一化输入数据
  ↓
3. self._planner(inputs)
   ├── encoder(inputs) → 编码特征
   ├── decoder(encoder_outputs, inputs)
   │   └── 检测到 model.eval() == True
   │   └── 自动执行采样:
   │       ├── 初始化噪声 x_T
   │       ├── DPM-Solver 迭代采样
   │       └── 返回 x_0 (预测轨迹)
   └── 返回 outputs['prediction']: [1, 1, T, 4]
  ↓
4. outputs_to_trajectory(outputs, ego_state_history)
   ├── 提取预测轨迹: [T, 4] (x, y, cos, sin)
   ├── 转换为 heading: atan2(sin, cos)
   ├── transform_predictions_to_states()
   │   └── 将相对坐标转换为绝对坐标
   └── 返回 InterpolatableState 列表
  ↓
5. 返回 InterpolatedTrajectory
```

---

## 📊 关键数据流

### 输入数据流

```
nuPlan 场景数据
  ↓
scenario_builder 加载场景
  ↓
每个时间步的 observation
  ├── EgoState (位置、速度、朝向)
  ├── DetectionsTracks (邻居车辆)
  ├── MapApi (地图信息)
  └── TrafficLightData (交通灯)
  ↓
DataProcessor.observation_adapter()
  ↓
模型输入格式 (Dict[str, torch.Tensor])
```

### 输出数据流

```
模型推理 + 采样
  ↓
outputs['prediction']: [1, 1, T, 4]
  ↓
outputs_to_trajectory()
  ↓
InterpolatableState 列表
  ├── position: (x, y)
  ├── heading: θ
  └── velocity: v
  ↓
InterpolatedTrajectory
  ↓
Ego Controller 执行
  ↓
更新仿真状态
```

---

## ⚙️ 配置传递机制

### Hydra 配置覆盖链

```
1. 默认配置
   nuplan/planning/script/config/simulation/default_simulation.yaml
   ↓
2. 仿真类型配置 (+simulation=$CHALLENGE)
   nuplan/planning/script/config/simulation/closed_loop_nonreactive_agents.yaml
   ↓
3. Planner 配置 (planner=$PLANNER)
   diffusion_planner/config/planner/diffusion_planner.yaml
   ↓
4. 命令行参数覆盖
   planner.diffusion_planner.config.args_file=$ARGS_FILE
   planner.diffusion_planner.ckpt_path=$CKPT_FILE
   scenario_builder=$SCENARIO_BUILDER
   scenario_filter=$SPLIT
   ↓
5. 最终配置对象 (DictConfig)
```

### DiffusionPlanner 配置加载

```python
# diffusion_planner/config/planner/diffusion_planner.yaml
diffusion_planner:
  config:
    args_file: ???  # 从命令行覆盖: planner.diffusion_planner.config.args_file
  ckpt_path: ???    # 从命令行覆盖: planner.diffusion_planner.ckpt_path

# planner.py
class DiffusionPlanner:
    def __init__(self, config: Config, ckpt_path: str, ...):
        # config 从 args_file 加载
        # ckpt_path 从 Hydra 配置传递
```

---

## 🎯 关键执行点

### 1. 模型加载时机

```python
# planner.py::initialize()
def initialize(self, initialization: PlannerInitialization):
    if self._ckpt_path is not None:
        state_dict = torch.load(self._ckpt_path, map_location=self._device)
        # 处理 DDP 前缀
        self._planner.load_state_dict(model_state_dict)
    self._planner.eval()  # 设置为评估模式
    self._planner = self._planner.to(self._device)
```

**执行时机**: 在 `build_simulations()` 中，为每个场景创建 Planner 时调用。

### 2. 采样触发时机

```python
# planner.py::compute_planner_trajectory()
def compute_planner_trajectory(self, current_input: PlannerInput):
    inputs = self.planner_input_to_model_inputs(current_input)
    inputs = self.observation_normalizer(inputs)
    _, outputs = self._planner(inputs)  # ← 这里触发采样
    # ...
```

**执行时机**: 每个仿真时间步，nuPlan 框架调用 `compute_planner_trajectory()`。

### 3. 结果保存时机

```python
# run_simulation.py
callbacks.on_simulation_end(simulation, ...)
  └── 保存到 $NUPLAN_EXP_ROOT/.../experiment_uid/
```

**保存内容**:
- 仿真日志 (`.nuboard` 文件)
- 指标结果 (JSON)
- 可视化数据

---

## 🔧 调试技巧

### 1. 检查配置是否正确

```bash
# 在脚本中添加调试输出
echo "NUPLAN_DEVKIT_ROOT: $NUPLAN_DEVKIT_ROOT"
echo "CKPT_FILE: $CKPT_FILE"
echo "ARGS_FILE: $ARGS_FILE"
```

### 2. 验证 Hydra 配置

```bash
# 只解析配置，不运行仿真
python $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py \
    +simulation=$CHALLENGE \
    planner=$PLANNER \
    --cfg job  # 打印完整配置
```

### 3. 单场景测试

修改 `scenario_filter` 为单个场景配置文件，快速测试。

---

## 📝 总结

`sim_diffusion_planner_runner.sh` 的执行流程可以概括为：

1. **脚本层**: 设置环境变量和参数
2. **Hydra 层**: 解析和合并配置
3. **nuPlan 层**: 构建仿真环境
4. **Planner 层**: 加载模型，处理输入输出
5. **仿真层**: 运行闭环仿真循环
6. **结果层**: 保存仿真结果和指标

整个过程是**自动化的**，用户只需配置好环境变量和文件路径，脚本会自动处理其余部分。

