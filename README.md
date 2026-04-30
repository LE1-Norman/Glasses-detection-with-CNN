# Glasses Classification using Convolutional Neural Networks

A deep learning project for binary image classification (glasses vs no glasses) using various CNN architectures and transfer learning.

## Project Description

This project implements and compares multiple Convolutional Neural Network architectures for detecting whether a person is wearing glasses in facial images. The study includes custom CNN architectures and transfer learning approach.

## Features

- **5 Custom CNN Architectures:**
  - CNN_v1: Baseline model
  - CNN_v2: Deep architecture with Leaky ReLU
  - CNN_v3: Model with Dropout regularization
  - CNN_v4: Model with Batch Normalization
  - CNN_v5: Hybrid model with mixed activations

- **Transfer Learning:** MobileNetV2 pretrained on ImageNet
- **Data Augmentation:** Random flips, rotations
- **Advanced Training:** Early stopping, learning rate scheduling, gradient clipping
- **Comprehensive Analysis:** Performance comparison across all architectures

## Results

| Model | Test Accuracy | Train-Val Gap |
|-------|--------------|---------------|
| MobileNetV2 (Transfer Learning) | 72.50% | -3.86% |
| CNN_v4 (BatchNorm) | 67.50% | 16.83% |
| CNN_v2 (Leaky ReLU) | 62.50% | 3.20% |
| CNN_v3 (Dropout) | 60.00% | 0.97% |
| CNN_v5 (Hybrid) | 60.00% | 0.88% |
| CNN_v1 (Baseline) | 60.00% | 26.27% |

**Best Model:** MobileNetV2 with transfer learning achieved the highest accuracy and best generalization.

## Technologies

- **Framework:** PyTorch
- **Language:** Python 3.11
- **Libraries:** NumPy, Pandas, Matplotlib, torchvision

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
