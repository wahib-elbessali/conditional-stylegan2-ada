# Conditional StyleGAN2-ADA for Medical Image Synthesis

Class-conditional GAN for synthetic medical image generation, trained across three imaging domains using parallel distributed weight averaging.

[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/wahib-elbessali/medical-image-gan)
[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada)

## Overview

This project adapts [StyleGAN2-ADA](https://arxiv.org/abs/2006.06676) to a class-conditional setting and trains it across three medical imaging datasets using a parallel distributed weight-averaging protocol (FedAvg). The goal is to generate high-quality labeled synthetic images that can augment downstream classification tasks.

## Datasets

| Dataset | Classes | Training images |
|---|---|---|
| Brain Tumor MRI | glioma, meningioma, no tumor, pituitary | 8 000 |
| NIH ChestX-ray14 (4-class subset) | No Finding, Effusion, Atelectasis, Pneumonia | train split |
| OASIS Alzheimer MRI | Non Demented, Very mild, Mild, Moderate Dementia | 86 437 |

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
generation.py / .ipynb             — bulk image generation from trained checkpoints
```

## Setup

```bash
pip install -r requirements.txt
```

Requires the following environment variables:

```bash
HF_TOKEN=...           # HuggingFace token (read access to model repo)
KAGGLE_API_TOKEN=...   # Kaggle token (dataset download)
KAGGLE_USERNAME=...    # Kaggle username
```

## Training

Notebooks are designed to run in [Marimo](https://marimo.io/) on MoLab (or any Marimo-compatible environment with GPU access).

Set `worker_id` (0–4) and HuggingFace repo credentials in the config cell of `distributed_training.py`, then run all cells.

## Pre-trained Models

Checkpoints available at [`wahib-elbessali/cgan-stylegan2-ada`](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada).

## References

- Karras et al., *Training Generative Adversarial Networks with Limited Data* (StyleGAN2-ADA), NeurIPS 2020
- Mirza & Osindero, *Conditional Generative Adversarial Nets*, 2014
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017
