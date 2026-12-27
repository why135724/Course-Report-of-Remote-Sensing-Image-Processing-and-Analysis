# Course Report: Remote Sensing Image Processing and Analysis

**Deep Learning for Building Extraction from Aerial & Satellite Imagery**

---

## Overview

This repository provides the PyTorch implementation for the course report **"Deep Learning-Based Building Extraction from Remote Sensing Imagery"**. It trains **U-Net** segmentation models with pretrained **EfficientNet-B4** and **SegFormer (`mit_b2`)** encoders using Run-Length Encoding (RLE) masks, data augmentation, Dice loss, and early stopping.

---

## Repository Structure

```text
Course-Report-of-Remote-Sensing-Image-Processing-and-Analysis/
├── data.ipynb                     # Exploratory data inspection & train/test split notebook
├── label.py                       # Decode RLE annotations into binary PNG masks
├── train_efficientnet_b4.py       # U-Net + EfficientNet-B4 training and evaluation
├── train_segformer.py             # U-Net + SegFormer (mit_b2) training and evaluation
├── train_timm_efficientnet_b4.py  # Alternative EfficientNet-B4 training script
├── predict.py                     # Batch inference, mask export, overlay visualization, and RLE CSV export
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Place the dataset (derived from the *Inria Aerial Image Labeling* benchmark) under `./data/`:

```text
data/
├── train/
├── test/
├── test_a/
├── train.csv
├── test.csv
└── test_a_samplesubmit.csv
```

Optionally decode RLE masks to PNG images:

```bash
python label.py
```

### 3. Train

```bash
python train_efficientnet_b4.py   # U-Net + EfficientNet-B4
python train_segformer.py         # U-Net + SegFormer (mit_b2)
```

Default hyperparameters: `BATCH_SIZE=8`, `LR=0.001` (Adam), `EPOCHS=50`, `PATIENCE=5` (early stopping on validation Dice). The best checkpoint is saved to `./checkpoints/best_model.pth`.

### 4. Inference & Submission Export

```bash
python predict.py
```

Generates predicted masks (`./pred_masks/`), image overlays (`./pred_overlays/`), and the RLE submission file (`test_a_samplesubmit_final.csv`).

---

## 中文说明

本仓库为《遥感图像处理与分析》课程报告（“基于深度学习的遥感图像建筑物提取技术研究”）配套代码，基于 PyTorch 与 `segmentation-models-pytorch` 实现：

- **数据与标注**：支持 RLE 编解码（`label.py`）、文件检查与训练/验证划分（`data.ipynb`），数据增强涵盖随机翻转、90° 旋转、亮度/对比度扰动与 ImageNet 标准化。
- **分割模型**：提供 **U-Net + EfficientNet-B4**（`train_efficientnet_b4.py` / `train_timm_efficientnet_b4.py`）与 **U-Net + SegFormer (`mit_b2`)**（`train_segformer.py`），采用 Dice Loss、Adam 优化器及验证集 Dice 早停策略。
- **推理与可视化**：`predict.py` 加载 `./checkpoints/best_model.pth`，输出预测掩码、原图叠加可视化结果及 RLE 提交 CSV。
