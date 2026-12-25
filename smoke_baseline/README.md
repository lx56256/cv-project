# Smoking 检测基线

使用 `SmokeDataset` 和 COCO 预训练的 `YOLO11s` 建立单类别 `smoking` 目标检测基线。

## 默认配置

- 模型：`yolo11s.pt`
- 输入尺寸：640
- 最大训练轮数：100
- 早停等待：20 epochs
- Batch size：4（适配本机 8GB 内存的 CPU 训练）
- Workers：2
- Device：CPU
- 随机种子：42
- 训练结束后使用 `best.pt` 在测试集评估

## 目录

- `train.py`：训练和测试入口。
- `download_images.py`：从 ModelScope 下载 LFS 指针对应的真实图片并校验 SHA-256。
- `audit_dataset.py`：检查 LFS 指针、损坏图片、缺失标签和非法坐标。
- `dataset_audit.json`：数据检查报告。
- `weights/`：预训练权重；当前 `yolo11s.pt` 来自 Ultralytics 官方 ModelScope 仓库，已通过 SHA-256 校验。
- `runs/yolo11s_baseline/weights/best.pt`：验证集表现最好的模型。
- `runs/yolo11s_baseline/weights/last.pt`：最近一次训练状态，用于断点续训。
- `runs/yolo11s_baseline_test/`：测试集指标和图表。

## 运行

在项目根目录 `/Users/lixu/Desktop/cigarette-butt` 执行：

```bash
# 首次准备环境
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r smoke_baseline/requirements.txt

# 如果图片仍是 Git LFS 指针，直接从 ModelScope 下载真实图片
.venv/bin/python smoke_baseline/download_images.py

# 数据完整性检查
.venv/bin/python smoke_baseline/audit_dataset.py

# 正式基线训练
.venv/bin/python smoke_baseline/train.py
```

断点续训：

```bash
.venv/bin/python smoke_baseline/train.py \
  --model smoke_baseline/runs/yolo11s_baseline/weights/last.pt --resume
```

注意：CPU 训练完整数据集可能耗时较长，每个 epoch 都会进行验证。模型效果以正式训练的验证集和独立测试集结果为准；测试集只用于最终评估，不参与模型选择。如需先进行较短实验，可手动添加 `--epochs 10`，但它不属于完整基线配置。
