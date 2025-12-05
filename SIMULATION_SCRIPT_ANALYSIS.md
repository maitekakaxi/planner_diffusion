# sim_diffusion_planner_runner.sh 脚本分析

## 📋 脚本作用

**`sim_diffusion_planner_runner.sh` 是用于进行闭环仿真测试的脚本**，它调用 nuPlan 仿真框架来评估训练好的 Diffusion-Planner 模型在实际驾驶场景中的表现。

---

## 🎯 核心功能

### 1. **闭环仿真测试**
- 在 nuPlan 仿真环境中运行模型
- 模拟真实的驾驶场景（ego 车辆根据模型规划轨迹行驶）
- 评估模型在实际驾驶中的表现（碰撞率、舒适度、进度等）

### 2. **两种挑战模式**

#### `closed_loop_nonreactive_agents`（非反应式）
- **特点**: 其他车辆按照原始轨迹行驶，**不会响应 ego 车辆的行为**
- **用途**: 测试模型在"静态"环境中的规划能力
- **难度**: 相对较低

#### `closed_loop_reactive_agents`（反应式）
- **特点**: 其他车辆会**响应 ego 车辆的行为**，动态调整轨迹
- **用途**: 测试模型在动态交互环境中的规划能力
- **难度**: 较高，更接近真实场景

### 3. **数据集分割选项**

- **`val14`**: 验证集（14 个场景）
- **`test14-random`**: 测试集（随机场景）
- **`test14-hard`**: 测试集（困难场景）

---

## 🔧 脚本配置

### 必需的环境变量

```bash
export NUPLAN_DEVKIT_ROOT="/path/to/nuplan-devkit"  # nuPlan 框架路径
export NUPLAN_DATA_ROOT="/path/to/data"              # 数据集路径
export NUPLAN_MAPS_ROOT="/path/to/maps"              # 地图路径
export NUPLAN_EXP_ROOT="/path/to/exp"                # 实验结果输出路径
```

### 关键参数

```bash
SPLIT="val14"  # 数据集分割
CHALLENGE="closed_loop_nonreactive_agents"  # 挑战类型
ARGS_FILE="./checkpoints/args.json"  # 训练参数文件
CKPT_FILE="./checkpoints/model.pth"  # 模型检查点
```

---

## 🔄 执行流程

```
1. 脚本启动
   ↓
2. 设置环境变量和参数
   ↓
3. 调用 nuPlan 的 run_simulation.py
   ↓
4. nuPlan 框架初始化
   ├── 加载场景 (scenarios)
   ├── 构建 DiffusionPlanner
   │   ├── 加载模型检查点
   │   └── 初始化模型为 eval 模式
   ├── 构建 Ego Controller（执行轨迹）
   ├── 构建 Observation（感知输入）
   └── 构建 Metric Engine（指标计算）
   ↓
5. 对每个场景运行仿真循环
   for scenario in scenarios:
       for each time_step:
           ├── 获取当前状态 (observation)
           ├── 调用 planner.compute_planner_trajectory()
           │   └── 模型推理 + 自动采样 → 生成轨迹
           ├── ego_controller.execute() → 执行轨迹
           ├── 更新仿真状态
           └── 计算指标（碰撞、舒适度等）
   ↓
6. 保存仿真结果
   ├── 仿真日志
   ├── 指标结果
   └── 可视化数据（用于 nuBoard）
```

---

## 📊 与评估脚本的区别

| 特性 | `evaluate_model.py` | `sim_diffusion_planner_runner.sh` |
|------|---------------------|-----------------------------------|
| **评估方式** | 开环评估（离线） | 闭环评估（在线仿真） |
| **输入数据** | 预处理的 `.npz` 文件 | nuPlan 原始场景数据 |
| **计算指标** | ADE, FDE, Miss Rate | 碰撞率、舒适度、进度、L2 误差等 |
| **执行环境** | 直接计算预测误差 | nuPlan 完整仿真环境 |
| **交互性** | 无交互（只看预测） | 有交互（ego 执行轨迹，影响环境） |
| **用途** | 快速验证模型精度 | 全面评估实际驾驶性能 |

---

## 🚀 使用方法

### 1. 配置脚本

编辑 `sim_diffusion_planner_runner.sh`，设置：
- nuPlan 环境变量路径
- 数据集分割 (`SPLIT`)
- 挑战类型 (`CHALLENGE`)
- 模型检查点路径 (`CKPT_FILE`, `ARGS_FILE`)

### 2. 运行仿真

```bash
bash sim_diffusion_planner_runner.sh
```

### 3. 查看结果

仿真完成后，结果保存在 `NUPLAN_EXP_ROOT` 目录下，可以使用 `run_nuboard.ipynb` 进行可视化。

---

## ⚙️ 关键参数说明

### GPU 配置
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  # 使用的 GPU
number_of_gpus_allocated_per_simulation=0.15  # 每个仿真分配的 GPU 比例
```

### 并行配置
```bash
worker=ray_distributed              # 使用 Ray 分布式
worker.threads_per_node=128         # 每个节点的线程数
distributed_mode='SINGLE_NODE'       # 单节点模式
```

### 实验标识
```bash
experiment_uid=$PLANNER/$SPLIT/$BRANCH_NAME/${FILENAME}_${TIMESTAMP}
```
用于区分不同的实验运行，结果会保存在对应的目录下。

---

## 📝 注意事项

1. **需要完整的 nuPlan 环境**
   - nuPlan devkit 已安装
   - 数据集和地图已下载
   - 环境变量正确配置

2. **模型检查点**
   - 确保 `args.json` 和 `model.pth` 路径正确
   - 检查点必须与训练时的配置一致

3. **GPU 资源**
   - 仿真会占用 GPU 资源
   - 如果同时训练，需要合理分配 GPU（使用 `CUDA_VISIBLE_DEVICES`）

4. **运行时间**
   - 闭环仿真比开环评估慢得多
   - 每个场景需要完整运行整个时间序列
   - 建议先用小数据集（如 `val14`）测试

---

## 🔗 相关文件

- **`run_nuboard.ipynb`**: 可视化仿真结果
- **`evaluate_model.py`**: 开环评估（ADE/FDE）
- **`sim_guidance_demo.sh`**: 带分类器引导的仿真演示
- **`diffusion_planner/planner/planner.py`**: Planner 接口实现

---

## 📚 参考文档

- [闭环测试流程说明](./ADE_FDE_AND_CLOSED_LOOP_EXPLANATION.md)
- [完整工作流程指南](./COMPLETE_WORKFLOW_GUIDE.md)
- [推理与采样流程](./INFERENCE_AND_SAMPLING_FLOW.md)

