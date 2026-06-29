# Conditional StyleGAN2-ADA for Medical Image Synthesis

Class-conditional GAN for synthetic medical image generation, trained across three imaging domains using parallel distributed weight averaging.

[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/wahib-elbessali/medical-image-gan)
[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-green)](https://huggingface.co/datasets/wahib-elbessali/cgan-stylegan2-ada-synthetic)

## Overview

This project adapts [StyleGAN2-ADA](https://arxiv.org/abs/2006.06676) to a class-conditional setting and trains it across three medical imaging datasets using a parallel distributed weight-averaging protocol. The goal is to generate high-quality labeled synthetic images that can augment downstream classification tasks.

## Datasets

| Dataset | Classes | Training images |
|---|---|---|
| Brain Tumor MRI | glioma, meningioma, no tumor, pituitary | 8 000 |
| NIH ChestX-ray14 (4-class subset) | No Finding, Effusion, Atelectasis, Pneumonia | ~54 000 (train split) |
| OASIS Alzheimer MRI | Non Demented, Very mild, Mild, Moderate Dementia | 86 437 |

ChestX-ray14 uses 4 classes selected for prevalence and diagnostic distinctness. OASIS uses a `StratifiedBatchSampler` to handle the severe class imbalance (67 222 Non Demented vs. 488 Moderate Dementia).

## Results

| Model | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|
| Brain MRI | 30.15 | 0.0158 | 2.99 |
| ChestX-ray14 | 30.62 | 0.0306 | 2.48 |
| OASIS | 16.52 | 0.0044 | 1.81 |

Brain MRI trained with 5 workers vs. 1-worker baseline at equal wall-clock time: **FID 30.15 vs. 70.08**.

## Repository Structure

```
distributed_training.py / .ipynb   — distributed training across 5 workers
evaluation.py / .ipynb             — FID, KID, IS + downstream classifier
README.md                          — this file
methodology.md                     — architecture, protocol, and full results
```

## Setup

```bash
pip install torch torchvision Pillow huggingface_hub marimo
```

Requires the following environment variables (set in the config cell of each notebook):

```
HF_TOKEN         — HuggingFace write token
KAGGLE_API_TOKEN — Kaggle API token
KAGGLE_USERNAME  — Kaggle username
```

## Training

Notebooks are designed to run in [Marimo](https://marimo.io/) on MoLab (or any Marimo-compatible environment with GPU access).

Set `worker_id` (0–4) and credentials in the config cell of `distributed_training.py`, then run all cells.

## Pre-trained Models

Checkpoints available at [`wahib-elbessali/cgan-stylegan2-ada`](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada).

Synthetic dataset (12 000 labeled images across all 3 domains) available at [`wahib-elbessali/cgan-stylegan2-ada-synthetic`](https://huggingface.co/datasets/wahib-elbessali/cgan-stylegan2-ada-synthetic).

## References

- Karras et al., *Training Generative Adversarial Networks with Limited Data* (StyleGAN2-ADA), NeurIPS 2020
- Mirza & Osindero, *Conditional Generative Adversarial Nets*, 2014
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
