# InP-Net: Hybrid Autoencoder-Transformer with Masked Attention for Image Inpainting

## Overview

InP-Net is a **hybrid deep learning architecture** that integrates **Autoencoders** and **Vision Transformers (ViTs)** for high-quality **image inpainting**.
It combines the **global contextual understanding** of transformers with the **spatial reconstruction capabilities** of autoencoders.
Our framework introduces:

* **Flexible masking strategies** (random + structured: center, corners, edges).
* **Dynamic masking ratios (0–90%)**, unlike fixed 75% in standard MAE.
* **Skip connections** for better gradient flow and local detail preservation.
* **Lightweight convolutional decoder** for efficient, high-fidelity reconstruction.
* **Self-supervised training** (no labeled data required).

## Key Features

* **Hybrid Design:** Combines transformer-based global reasoning + CNN-based spatial reconstruction.
* **Structured Masking:** Beyond random masking, supports region-specific masking.
* **Flexible Ratios:** Works from 0% (auto-reconstruction) to 90% missing regions.
* **GAN Loss Integration:** Enhances realism with adversarial training.
* **Efficiency:** Lightweight decoder makes it practical for real-time applications.

## Architecture

1. **Patch Embedding** – Converts image into tokens.
2. **Vision Transformer Encoder** – Extracts global context.
3. **Skip Connections** – Pass mid-layer features directly to decoder.
4. **Lightweight Decoder** – Reconstructs the image with transposed convolutions & residual blocks.
5. **Loss Functions:**

   * MSE Reconstruction Loss
   * Optional GAN Loss (`LTotal = λ1 * LMSE + λ2 * LGAN`)

## Dataset

We use the **Places365 dataset** (1.8M images across 365 scene categories).

* Preprocessed to **224×224 resolution**.
* Standard augmentations: random flips, rotations, crops.
* Normalized to `[0,1]` range.

## Training Setup

* **Framework:** PyTorch 1.9.0 + torchvision
* **Optimizer:** AdamW (lr = 1e-3, cosine annealing, weight decay = 1e-4)
* **Batch Size:** 32
* **Epochs:** 30 (with early stopping)
* **Hardware:** NVIDIA GPU (K80/P100/V100 on Colab)

### Training Strategies

* Dynamic masking ratios (0–90%).
* Mask warm-up scheduling.
* Self-supervised learning (no labels required).

## Results

* Outperforms baseline MAE on **reconstruction quality & realism**.
* Structured masking (center, corners) improves contextual recovery.
* Skip connections significantly boost **texture preservation**.
* GAN loss enhances **visual sharpness**.

Example:

* **25%, 75%, 90% masking ratios** tested.
* **Dynamic masks + skip connections** produced coherent, realistic outputs.
