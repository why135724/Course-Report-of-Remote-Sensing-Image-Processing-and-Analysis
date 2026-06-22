# **《遥感图像处理与分析》课程报告-基于深度学习的遥感图像建筑物提取技术研究**

## 代码介绍

本项目为《遥感图像处理与分析》课程配套实践内容，对应“基于深度学习的遥感图像建筑物提取技术研究”选题。系统基于 PyTorch 框架构建，面向航空与卫星影像，实现建筑物语义分割。项目融合了现代图像分割算法、数据增强策略及训练稳定性控制机制，能够在样本规模有限的条件下获得稳定的分割结果。

核心特点：

- 采用 EfficientNet‑B4 或 SegFormer 作为编码器的 U‑Net 网络结构，兼顾推理效率与分割精度
- 实现 RLE（Run Length Encoding）编解码机制，有效降低标注数据的存储与传输开销
- 构建完整的数据增强流程，显著提升模型的泛化能力与鲁棒性
- 选用 Dice 系数作为主要评价指标，更贴合分割任务特性
- 引入 Early Stopping（早停）机制，在防止过拟合的同时减少无效训练时间

数据集下载（截取自Inria Aerial Image Labeling数据集）：

- 见课程报告摘要

## 功能实现逻辑

### 1. 数据预处理
- BuildingDataset类 ：
  
  - 自动处理文件名大小写问题
  - 自动添加文件扩展名
  - 处理缺失文件情况(创建空白图像)
  - RLE解码转换为二值mask
- 数据增强 ：
  
  - 随机水平/垂直翻转
  - 随机旋转90度
  - 随机亮度/对比度调整
  - 标准化处理(使用ImageNet均值方差)
### 2. 模型架构
- U-Net with EfficientNet-B4 or SegFormer ：
  - 编码器部分使用预训练的EfficientNet-B4或SegFormer
  - 解码器部分实现标准的U-Net结构
  - 输出单通道logits
### 3. 训练流程
- 损失函数 ：Dice Loss(直接从logits计算)
- 优化器 ：Adam(lr=0.001)
- 早停机制 ：验证集Dice系数连续5个epoch不提升则停止
- 模型保存 ：保存验证集表现最好的模型
### 4. 评估指标
- Dice系数 ：衡量预测mask与真实mask的重叠程度
- 可视化 ：展示原图、真实mask和预测mask的对比



## 快速开始

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 训练Efficientnet_b4模型：

```bash
python train_efficientnet_b4.py
```

3. 训练SegFormer模型：

```bash
python train_segformer.py
```

4. 配置参数：

```bash
BATCH_SIZE : 批次大小(默认8)
LR : 学习率(默认0.001)
EPOCHS : 最大训练轮数(默认50)
PATIENCE : 早停耐心值(默认5)
```
