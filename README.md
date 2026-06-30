# 子宫内膜病灶检测 - YOLO训练项目

基于YOLO的子宫内膜病灶目标检测项目。

## 项目结构

```
immune/
├── dataset/              # 原始数据集
│   ├── data/            # 原始图像
│   ├── label/           # PNG分割掩码
│   └── labels_yolo/     # YOLO格式标签
├── data/                # 划分后的数据集（运行split_dataset.py后生成）
│   ├── train/           # 训练集
│   ├── val/             # 验证集
│   └── test/            # 测试集
├── convert_mask_to_yolo.py  # 掩码转YOLO格式脚本
├── split_dataset.py     # 数据集划分脚本
├── train.py            # 训练脚本
├── config.yaml         # 训练配置文件
└── requirements.txt    # 依赖包列表
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用流程

### 1. 转换掩码到YOLO格式

如果还没有YOLO格式标签，运行：

```bash
python convert_mask_to_yolo.py \
    --data_dir dataset/data \
    --label_dir dataset/label \
    --output_dir dataset/labels_yolo \
    --class_id 0 \
    --min_area 10
```

### 2. 划分数据集

将原始数据集划分为训练集、验证集和测试集：

```bash
python split_dataset.py \
    --source-images dataset/data \
    --source-labels dataset/labels_yolo \
    --output data \
    --train-ratio 0.7 \
    --val-ratio 0.2 \
    --test-ratio 0.1 \
    --seed 42
```

参数说明：
- `--source-images`: 源图像目录
- `--source-labels`: 源标签目录
- `--output`: 输出目录
- `--train-ratio`: 训练集比例（默认0.7）
- `--val-ratio`: 验证集比例（默认0.2）
- `--test-ratio`: 测试集比例（默认0.1）
- `--seed`: 随机种子（默认42）
- `--stratify`: 按类别分层划分（可选）

### 3. 配置训练参数

编辑 `config.yaml` 文件，调整训练参数：

```yaml
model:
  version: 'yolov8n'  # 模型版本：yolov8n/s/m/l/x
  img_size: 640      # 图像尺寸

training:
  epochs: 100        # 训练轮数
  batch_size: 16     # 批次大小
  device: 'cuda'     # 训练设备
  lr0: 0.01         # 初始学习率
```

### 4. 开始训练

```bash
python train.py
```

训练脚本会自动：
1. 读取 `config.yaml` 配置文件
2. 准备数据集（生成 `dataset.yaml`）
3. 加载YOLO模型
4. 开始训练
5. 训练完成后在测试集上评估
6. 输出测试结果（mAP、精确率、召回率等）

## 训练输出

训练完成后，结果保存在 `runs/train/` 目录下：

- `weights/best.pt`: 最佳模型权重
- `weights/last.pt`: 最后一轮模型权重
- `test/test_results.json`: 测试集评估结果
- `results.png`: 训练曲线图
- `confusion_matrix.png`: 混淆矩阵

## 类别说明

- `0: lesion` - 子宫内膜病灶区域（单类别检测）

## 小目标检测优化建议

根据数据集分析，大部分病灶区域面积占比很小（<5%），属于小目标检测任务。建议：

1. **提高图像分辨率**：将 `img_size` 从 640 提升到 1280
2. **使用更大的模型**：将 `version` 从 `yolov8n` 改为 `yolov8m` 或 `yolov8l`
3. **调整数据增强**：
   - 启用 `copy_paste: 0.3` 增加小目标样本
   - 调整 `scale: 0.9` 让图像缩小，小目标相对变大
4. **降低检测阈值**：
   - `conf_threshold: 0.1` 检测更多小目标
   - `iou_threshold: 0.4` 对小目标更宽容

## 常见问题

### 1. CUDA内存不足

减小 `batch_size` 或 `img_size`：

```yaml
training:
  batch_size: 8  # 从16减小到8
model:
  img_size: 512   # 从640减小到512
```

### 2. 训练速度慢

- 使用GPU：确保 `device: 'cuda'`
- 减小 `workers` 数量
- 使用更小的模型：`yolov8n`

### 3. mAP较低

- 检查数据标注质量
- 增加训练轮数 `epochs`
- 使用更大的模型
- 调整学习率
- 参考"小目标检测优化建议"

## 许可证

本项目仅供学习和研究使用。
