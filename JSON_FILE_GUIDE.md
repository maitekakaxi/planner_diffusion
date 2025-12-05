# diffusion_planner_training.json 文件指南

## 📋 问题：没有 JSON 文件能否训练？

### 答案：**不能，必须要有这个文件**

原因：
- `DiffusionPlannerData` 类在初始化时需要读取这个文件
- 这个文件告诉程序数据目录中有哪些 `.npz` 文件
- 没有这个文件，训练代码无法知道要加载哪些数据

## 🔧 解决方案

### 方案 1：等待对方提供（推荐）

**优点**：
- 最快最简单
- 文件已经生成好，直接使用
- 避免在 OSS 上扫描文件（会很慢）

**缺点**：
- 需要等待

### 方案 2：自己生成 JSON 文件

如果对方无法提供，可以自己生成：

```bash
python generate_training_json.py \
  --data_dir /mnt/data/nuplan_dataset/cache \
  --output diffusion_planner_training.json
```

**⚠️ 重要提示**：
- 由于数据在 OSS 上，`os.listdir()` 会很慢
- 100万条数据可能需要 **10-30分钟** 甚至更长时间
- 建议在非训练时间运行，或者使用后台任务

**后台运行示例**：
```bash
nohup python generate_training_json.py \
  --data_dir /mnt/data/nuplan_dataset/cache \
  --output diffusion_planner_training.json \
  > generate_json.log 2>&1 &
```

### 方案 3：使用已有的 JSON 文件模板

如果知道文件命名规律，可以手动创建或修改 JSON 文件：

```json
[
  "scenario_0001.npz",
  "scenario_0002.npz",
  "scenario_0003.npz",
  ...
]
```

但这种方法不推荐，因为：
- 需要知道所有文件名
- 容易出错
- 不如直接扫描生成

## 📝 JSON 文件格式

`diffusion_planner_training.json` 是一个简单的 JSON 数组，包含所有 `.npz` 文件名：

```json
[
  "scenario_0001.npz",
  "scenario_0002.npz",
  "scenario_0003.npz",
  ...
]
```

**注意**：
- 文件名是**相对路径**（只有文件名，不包含目录路径）
- 文件顺序**不重要**（训练时会随机打乱）
- 文件名必须与实际文件匹配

## 🚀 快速开始

### 如果对方能提供 JSON 文件：

1. 将 JSON 文件放到合适的位置，例如：
   ```bash
   /mnt/data/nuplan_dataset/diffusion_planner_training.json
   ```

2. 配置训练脚本：
   ```bash
   TRAIN_SET_PATH="/mnt/data/nuplan_dataset/cache"
   TRAIN_SET_LIST_PATH="/mnt/data/nuplan_dataset/diffusion_planner_training.json"
   ```

3. 验证文件（可选）：
   ```bash
   python verify_data_files.py \
     --data_dir /mnt/data/nuplan_dataset/cache \
     --json_path /mnt/data/nuplan_dataset/diffusion_planner_training.json \
     --sample_size 100
   ```

### 如果需要自己生成：

1. 运行生成脚本：
   ```bash
   python generate_training_json.py \
     --data_dir /mnt/data/nuplan_dataset/cache \
     --output diffusion_planner_training.json
   ```

2. 等待生成完成（可能需要很长时间）

3. 验证生成的文件：
   ```bash
   # 快速检查 JSON 格式
   python verify_data_files.py \
     --data_dir /mnt/data/nuplan_dataset/cache \
     --json_path diffusion_planner_training.json \
     --quick
   ```

## ⏱️ 时间估算

对于 100 万条数据在 OSS 上：

| 操作 | 预计时间 |
|------|---------|
| 等待对方提供 JSON | 几分钟到几小时（取决于对方响应） |
| 自己生成 JSON | 10-30 分钟（取决于网络速度） |
| 验证 JSON 文件 | 几秒到几分钟（采样检查） |

## 💡 建议

1. **优先等待对方提供**：最快最可靠
2. **如果必须自己生成**：
   - 在非训练时间运行
   - 使用后台任务
   - 监控生成进度
3. **生成后验证**：使用 `verify_data_files.py` 确保文件匹配

## 🔍 验证生成的文件

生成后，建议验证：

```bash
# 1. 检查 JSON 格式
python verify_data_files.py \
  --data_dir /mnt/data/nuplan_dataset/cache \
  --json_path diffusion_planner_training.json \
  --quick

# 2. 采样验证文件匹配（不遍历全部）
python verify_data_files.py \
  --data_dir /mnt/data/nuplan_dataset/cache \
  --json_path diffusion_planner_training.json \
  --sample_size 100
```

