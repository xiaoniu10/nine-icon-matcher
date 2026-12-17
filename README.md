# Nine-Grid Icon Matcher

基于双编码器（提示图标编码器 + 宫格照片编码器）+ 匹配头的九宫格图标点击识别模型。

给定一张 344x384 的九宫格验证码图片（3x3 宫格 + 左下角提示图标），模型输出需要点击的宫格编号（1~9）及对应像素坐标。

## 模型结构

- `prompt_encoder.onnx`：提示图标编码器（ResNet18 底座，输出 256 维嵌入）
- `cell_encoder.onnx`：宫格照片编码器（ResNet18 底座，输出 256 维嵌入）
- `matcher.onnx`：匹配头（输入两个嵌入的拼接特征 [cell, prompt, cell*prompt]，输出每个格子的匹配分数）

推理流程：提示图标与 9 个格子分别编码 → 余弦相似度 + 匹配头分数融合 → 排序后按最大间隔分割选出具中格子。

## 快速开始

```bash
pip install -r requirements.txt
python inference.py --image demo.jpg
```

输出示例：

```
命中格子: [1, 3, 6]
像素坐标: (57, 57) (287, 57) (287, 172)
```

## 数据集

`data/crops/<uid>/` 内为切图样本（prompt.jpg = 提示图标，cell_1.jpg ~ cell_9.jpg = 九宫格），`data/labels.json` 为人工核对标注，`data/label_vocab.txt` 为 100 类别词表。

- 样本数：615（独立图片，人工逐条核对）
- 类别数：65（词表共 100 类）

labels.json 格式：

```json
[{"uid": "...", "label": "comb", "cells": [3, 4, 5]}]
```

## 训练

```bash
pip install torch torchvision
python train.py --epochs 40
```

训练完成自动导出 ONNX 至 `models/`（会覆盖发布权重，注意备份）。

## 评测

在 615 张人工核对样本上（最终轮权重）：

- 集合完全一致：84.7%（训练集拟合口径）
- 至少点对一个：97.4%

## 文件结构

```
models/          模型权重（ONNX）+ meta.json
data/            切图样本 + labels.json + label_vocab.txt
inference.py     单张/批量推理
train.py         训练脚本
requirements.txt 依赖
```

## 免责声明

本项目仅供学习与研究使用。
