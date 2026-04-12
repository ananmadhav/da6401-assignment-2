# Multi-Task Visual Perception Pipeline

Name: Anan Madhav T V
Roll No: MM22B013

### Oxford-IIIT Pet Breed Classification, Localization, and Segmentation

This repository contains the implementation of a comprehensive **visual
perception pipeline built using PyTorch** for the course **DA6401:
Introduction to Deep Learning**.\
The project uses a **unified architecture** to simultaneously perform
three distinct computer vision tasks on the **Oxford-IIIT Pet Dataset**.

------------------------------------------------------------------------

## Project Resources

-   **W&B Public Report:** \[https://api.wandb.ai/links/mm22b013-/gvi301gf\]
-   **GitHub Repository:** \[https://github.com/ananmadhav/da6401-assignment-2\]

------------------------------------------------------------------------

## Key Features

### 1. Unified Multi-Task Architecture

A **single-pass model** that branches from a shared **VGG11 backbone**
into three specialized heads:

-   **Classification Head**\
    Identifies **37 pet breeds** using a **37-class logit output**.

-   **Detection Head**\
    Regresses bounding box coordinates:\
    *(X_center, Y_center, width, height)*

-   **Segmentation Head**\
    Generates **dense pixel-wise spatial maps** using a **U-Net inspired
    symmetric decoder**.

------------------------------------------------------------------------

### 2. Custom Implementations

**VGG11 from Scratch**\
Built using standard `torch.nn` modules without using pretrained models.

**Custom Dropout Layer**\
A custom-engineered Dropout module (inheriting from `torch.nn.Module`)
that supports:

-   Inverted dropout scaling
-   Deterministic evaluation

**Custom IoU Loss**\
A mathematically stable **Intersection over Union (IoU) loss function**
for accurate bounding box regression.

------------------------------------------------------------------------

### 3. Advanced Segmentation Decoder

-   **Symmetric Path**\
    Mirrors the VGG11 encoder to rebuild spatial resolution.

-   **Learnable Upsampling**\
    Uses **Transposed Convolutions** instead of interpolation.

-   **Feature Fusion**\
    Implements **skip connections** by concatenating encoder feature
    maps with decoder layers to preserve spatial detail.

------------------------------------------------------------------------

## Evaluation Metrics

The pipeline is evaluated using the following metrics:

-   **Classification:** Macro F1 Score\
-   **Detection:** Mean Average Precision (mAP)\
-   **Segmentation:** Dice Similarity Coefficient

------------------------------------------------------------------------

## 🛠️ Installation & Usage

### Prerequisites

Ensure the following libraries are installed:

    torch
    numpy
    matplotlib
    scikit-learn
    wandb
    albumentations

------------------------------------------------------------------------

### Running Inference

To run the model on a single image:

``` bash
python3 inference.py --image_path "path/to/image.jpg"
```

------------------------------------------------------------------------

## Project Reflection

This project explores:

-   The **regularization effects of Batch Normalization and Dropout**
-   A **meta-analysis of transfer learning strategies**:
    -   Strict fine-tuning
    -   Partial fine-tuning
    -   Full fine-tuning

Additional insights including **feature map analysis** and
**"in-the-wild" generalization experiments** are documented in the
**Weights & Biases report**.

------------------------------------------------------------------------
