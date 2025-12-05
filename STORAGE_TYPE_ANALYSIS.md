# 存储类型分析

## 📊 当前存储情况

### `/mnt/data/nuplan_dataset` - **OSS 网络存储** ❌
- **类型**: `ossfs2` (OSS 文件系统挂载)
- **特点**: 网络存储，通过 FUSE 挂载
- **速度**: 慢（10-100 MB/s，受网络影响）
- **延迟**: 高（网络延迟）
- **当前状态**: 这就是为什么 GPU 利用率低的原因

### `/mnt/workspace` - **本地磁盘** ✅
- **类型**: `/dev/vda` (本地 ext4 磁盘)
- **大小**: 30GB
- **状态**: **已满（100%）**
- **速度**: 快（本地 I/O，~1.8 GB/s）
- **问题**: 空间不足，无法使用

### 根目录 `/` - **本地存储** ✅
- **类型**: 本地文件系统
- **大小**: 1.5TB 可用
- **速度**: 快（本地 I/O）
- **推荐**: 最佳选择！

## ⚠️ 重要区别

**`/mnt/` 目录本身不是存储类型**，它只是一个挂载点目录。关键看**挂载的是什么**：

- `/mnt/data/nuplan_dataset` → **OSS**（网络存储，慢）
- `/mnt/workspace` → **本地磁盘**（快，但空间不足）
- `/mnt/local_data` → 如果挂载到根目录，就是**本地存储**（快）

## 🎯 推荐方案

### 方案 1：使用根目录下的 `/data/`（推荐）

```bash
# 创建目录（使用根目录的1.5TB空间）
mkdir -p /data/diffusion_planner_training

# 复制数据
rsync -avh --progress \
    /mnt/data/nuplan_dataset/*.npz \
    /data/diffusion_planner_training/
```

**优点**：
- ✅ 本地存储，速度快
- ✅ 空间充足（1.5TB）
- ✅ 性能最佳

### 方案 2：在 `/mnt/` 下创建本地目录

```bash
# 创建目录（会使用根目录空间）
mkdir -p /mnt/local_training_data

# 复制数据
rsync -avh --progress \
    /mnt/data/nuplan_dataset/*.npz \
    /mnt/local_training_data/
```

**注意**：这也会使用根目录的空间，和方案1效果相同。

## 📈 性能对比

| 存储位置 | 存储类型 | 读取速度 | GPU利用率 | Batch时间 |
|---------|---------|---------|-----------|-----------|
| `/mnt/data/nuplan_dataset` | OSS | 10-100 MB/s | 0-20% | 25-40秒 |
| `/mnt/workspace` | 本地 | ~1.8 GB/s | 60-90% | 2-8秒 |
| `/data/` 或 `/mnt/local_*` | 本地 | ~1.8 GB/s | 60-90% | 2-8秒 |

## ✅ 结论

**是的，如果把数据放到 `/mnt/` 下的本地目录（不是 `/mnt/data/`），就是本地存储，会比 OSS 快很多！**

但需要注意：
1. ❌ `/mnt/data/` = OSS（慢）
2. ✅ `/mnt/workspace` = 本地（快，但空间不足）
3. ✅ `/mnt/local_*` = 本地（快，使用根目录空间）
4. ✅ `/data/` = 本地（快，推荐）

**推荐使用 `/data/diffusion_planner_training`**，因为：
- 路径清晰
- 空间充足（1.5TB）
- 本地存储，速度快

