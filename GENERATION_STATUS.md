# JSON 文件生成状态

## 📊 当前状态

✅ **生成脚本已启动并在后台运行**

- 脚本：`generate_training_json.py`
- 数据目录：`/mnt/data/nuplan_dataset`
- 输出文件：`/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json`

## ⏱️ 预计时间

由于数据在 OSS 上，扫描 100 万条数据可能需要：
- **10-30 分钟**（取决于网络速度和 OSS 性能）

## 🔍 检查进度

### 方法 1：使用检查脚本
```bash
./check_generation_progress.sh
```

### 方法 2：手动检查
```bash
# 检查文件是否已生成
ls -lh /mnt/workspace/Diffusion-Planner/diffusion_planner_training.json

# 如果文件存在，查看包含的文件数量
python3 -c "import json; f=open('diffusion_planner_training.json'); data=json.load(f); print(f'包含 {len(data)} 个文件')"
```

### 方法 3：检查进程状态
```bash
ps aux | grep generate_training_json | grep -v grep
```

### 方法 4：查看日志（如果有）
```bash
tail -f generate_json.log
```

## ✅ 生成完成后的验证

生成完成后，建议验证文件：

```bash
# 快速验证 JSON 格式
python verify_data_files.py \
  --data_dir /mnt/data/nuplan_dataset \
  --json_path /mnt/workspace/Diffusion-Planner/diffusion_planner_training.json \
  --quick

# 采样验证文件匹配（只检查100个文件，不遍历全部）
python verify_data_files.py \
  --data_dir /mnt/data/nuplan_dataset \
  --json_path /mnt/workspace/Diffusion-Planner/diffusion_planner_training.json \
  --sample_size 100
```

## 🚀 生成完成后

生成完成后，可以配置训练脚本：

```bash
# 在 torch_run.sh 中设置
TRAIN_SET_PATH="/mnt/data/nuplan_dataset"
TRAIN_SET_LIST_PATH="/mnt/workspace/Diffusion-Planner/diffusion_planner_training.json"
```

## ⚠️ 注意事项

1. **不要中断进程**：如果中断，需要重新运行
2. **网络稳定性**：确保网络连接稳定
3. **磁盘空间**：JSON 文件可能较大（几 MB 到几十 MB）
4. **如果生成失败**：检查日志文件或重新运行

## 📝 如果生成失败

如果生成失败，可以：

1. 检查错误日志
2. 重新运行脚本
3. 或者等待对方提供 JSON 文件

