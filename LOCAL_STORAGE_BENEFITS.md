# 本地存储 vs OSS 性能对比

## 📊 数据大小

- **实际数据大小**: ~146GB（已确认）
- **文件数量**: 1,000,000 个 .npz 文件
- **平均文件大小**: ~150KB/文件

## ⚡ 性能提升预期

### 读取速度对比

| 存储类型 | 读取速度 | 延迟 |
|---------|---------|------|
| OSS (网络) | 10-100 MB/s | 高（网络延迟） |
| 本地 SSD | 500-3000 MB/s | 低（本地I/O） |

### 训练速度对比

| 指标 | OSS存储 | 本地存储 | 提升倍数 |
|------|---------|---------|---------|
| Batch时间 | 25-40秒 | **2-8秒** | **5-15倍** |
| GPU利用率 | 0-20% | **60-90%** | **3-4倍** |
| 每个epoch | ~3.4小时 | **0.3-0.7小时** | **5-10倍** |
| 500 epochs | ~72天 | **6-15天** | **5-10倍** |

## 💾 空间需求

- **数据大小**: ~146GB
- **可用空间**: 
  - `/mnt/workspace`: 28GB（不够）
  - `/tmp`: 28GB（不够）
  - `/` (根目录): 1.5TB（足够！）

**推荐位置**: `/mnt/workspace/Diffusion-Planner/data_local`

## 🚀 复制方案

### 方案 1：完整复制（推荐）

```bash
cd /mnt/workspace/Diffusion-Planner

# 后台运行复制（避免中断）
nohup ./copy_data_to_local.sh > copy.log 2>&1 &

# 查看进度
tail -f copy.log
```

**预计时间**: 10-30分钟（取决于网络速度）

### 方案 2：使用 rsync（支持断点续传）

```bash
mkdir -p /mnt/workspace/Diffusion-Planner/data_local

rsync -avh --progress \
    /mnt/data/nuplan_dataset/*.npz \
    /mnt/workspace/Diffusion-Planner/data_local/
```

## ✅ 复制后的配置

### 1. 更新训练脚本

编辑 `torch_run.sh`:
```bash
# 修改这一行
TRAIN_SET_PATH="/mnt/workspace/Diffusion-Planner/data_local"  # 改为本地路径
```

### 2. 验证数据

```bash
# 检查文件数量
find /mnt/workspace/Diffusion-Planner/data_local -name "*.npz" | wc -l
# 应该输出: 1000000
```

### 3. 重新启动训练

```bash
cd /mnt/workspace/Diffusion-Planner
./torch_run.sh
```

## 📈 预期改善

### 训练速度
- **当前**: 25-40秒/batch
- **预期**: 2-8秒/batch
- **提升**: 5-15倍

### GPU利用率
- **当前**: 0-20%
- **预期**: 60-90%
- **提升**: 3-4倍

### 训练时间
- **当前**: ~72天（500 epochs）
- **预期**: 6-15天（500 epochs）
- **节省**: 57-66天

## ⚠️ 注意事项

1. **复制时间**: 146GB数据，预计10-30分钟
2. **空间检查**: 确保有足够空间（至少200GB）
3. **中断恢复**: 使用rsync支持断点续传
4. **验证**: 复制后验证文件数量

## 🎯 建议

**强烈推荐**将数据复制到本地，因为：
1. ✅ 性能提升显著（5-15倍）
2. ✅ 训练时间大幅缩短（从72天到6-15天）
3. ✅ GPU利用率大幅提升（从0-20%到60-90%）
4. ✅ 数据大小合理（146GB，可以接受）
5. ✅ 有足够空间（根目录有1.5TB）

**操作步骤**：
1. 运行 `./copy_data_to_local.sh` 复制数据
2. 更新 `torch_run.sh` 中的路径
3. 重新启动训练
4. 享受5-15倍的训练速度提升！

