# Conditional StyleGAN2-ADA for Medical Image Synthesis

Class-conditional GAN for synthetic medical image generation across three imaging domains, trained with parallel distributed weight averaging across 5 GPU workers.

[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/wahib-elbessali/medical-image-gan)
[![Models](https://img.shields.io/badge/Models-HuggingFace-yellow)](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada)
[![Dataset](https://img.shields.io/badge/Synthetic%20Dataset-HuggingFace-green)](https://huggingface.co/datasets/wahib-elbessali/cgan-stylegan2-ada-synthetic)

## Technologies

| | |
|---|---|
| **PyTorch** | Model implementation and training |
| **StyleGAN2-ADA** | Custom implementation — no external GAN library |
| **Marimo** | Reactive Python notebooks for training and evaluation |
| **HuggingFace Hub** | Checkpoint storage and cross-worker weight sync |
| **Gradio** | Interactive demo app (`app.py`) |
| **Kaggle API** | Dataset download |

## Architecture

### Model

The generator is a StyleGAN2 synthesis network with a mapping network that mixes a latent vector `z` with a learned class embedding before producing styles. Each synthesis block applies weight-modulated convolution (ModulatedConv2d) followed by stochastic noise injection, progressing from a 4×4 learned constant up to 128×128. RGB outputs are accumulated across blocks via skip connections (progressive growing without retraining).

The discriminator uses a mirrored ResNet-style architecture with a projection head: the class embedding is inner-producted with the final feature vector before the real/fake score, which conditions the discriminator without altering its architecture significantly (Mirza & Osindero, 2014).

**Adaptive Discriminator Augmentation (ADA):** to stabilize training under limited data (≤1000 images per class), augmentation probability is adjusted dynamically at each step so that discriminator sign accuracy on real images stays near a target threshold. This prevents the discriminator from memorizing the training set, which is the primary failure mode of GANs at small dataset sizes.

All models: 128×128 px, single-channel (grayscale), z/w/embed dim = 512.

### Fine-tuning

The Brain MRI model is trained from scratch. ChestX-ray14 and OASIS are each independently fine-tuned from the Brain MRI checkpoint — not sequentially. Both fine-tunes start from the same Brain MRI weights, with fresh optimizers and ADA reset to p=0. This allows cross-domain transfer without creating a dependency chain between the two target domains.

| Model | Starting point | Rounds | Steps/worker |
|---|---|---|---|
| Brain MRI | random init | 20 | 40 000 |
| ChestX-ray14 | Brain MRI ckpt | 10 | 20 000 |
| OASIS | Brain MRI ckpt | 10 | 20 000 |

### Distributed Training

5 workers (independent GPU instances) train in parallel. After every `sync_every=2000` local steps, each worker uploads G and D weights as fp16 to a shared HuggingFace Hub repo, writes an atomic ready signal, polls until all workers are ready, then downloads all peers' weights, averages them (fp16 → fp32 → element-wise mean → load back), and resets G_ema from the averaged G. No gradient sharing — only periodic weight averaging (McMahan et al., 2017).

- **Bandwidth:** ~70 MB per worker per round (fp16, half of fp32)
- **Sync timeout:** 45 minutes per round
- **No dedicated server** — workers coordinate entirely via HuggingFace Hub file polling

## Datasets

| Dataset | Classes | Training images |
|---|---|---|
| Brain Tumor MRI | glioma, meningioma, no tumor, pituitary | 8 000 (train split only) |
| NIH ChestX-ray14 | No Finding, Effusion, Atelectasis, Pneumonia | train split (4 of 14 classes) |
| OASIS Alzheimer MRI | Non Demented, Very mild, Mild, Moderate Dementia | 86 437 |

ChestX-ray14: the 4 classes were selected for prevalence and diagnostic distinctness, keeping the task tractable and avoiding sparse classes with too few examples to stabilize class-conditional training.

OASIS: severe class imbalance (67 222 Non Demented vs. 488 Moderate Dementia). A `StratifiedBatchSampler` ensures each batch contains equal samples per class regardless of underlying frequencies.

## Results

### Generation quality

Both the distributed (5-worker) and baseline (1-worker) Brain MRI models were trained for the **same wall-clock duration**.

| Model | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|
| **Distributed — Brain MRI** | **30.15** | **0.0158** | **2.99** |
| Baseline — Brain MRI | 70.08 | 0.0318 | 2.78 |
| Distributed — ChestX-ray14 | 30.62 | 0.0306 | 2.48 |
| Distributed — OASIS | 16.52 | 0.0044 | 1.81 |

### Downstream utility (ResNet-18 classifier — Brain MRI)

- **Cond A:** real train → real test (ceiling reference)
- **Cond B:** real + synthetic train → real test (augmentation test)
- **Cond C:** synthetic-only train → real test (coverage test)

| Model | Cond A acc/F1 | Cond B acc/F1 | Cond C acc/F1 |
|---|---|---|---|
| Distributed | 0.885 / 0.884 | **0.832 / 0.832** | 0.967 / 0.967 |
| Baseline | 0.921 / 0.921 | 0.450 / 0.397 | 0.938 / 0.939 |

Adding baseline synthetic images to real training data collapses classifier F1 from 0.921 to 0.397. The distributed model's synthetic images are safe to mix — F1 stays at 0.832.

### Per-class KID — Brain MRI

| Class | Distributed | Baseline |
|---|---|---|
| glioma_tumor | 0.0195 | 0.1505 |
| meningioma_tumor | 0.0146 | 0.0299 |
| no_tumor | 0.0153 | 0.0334 |
| pituitary_tumor | 0.0344 | 0.0679 |

## Repository Structure

```
distributed_training.py / .ipynb   — distributed training across 5 workers
evaluation.py / .ipynb             — FID, KID, IS + downstream classifier
app.py                             — Gradio demo app
README.md                          — this file
```

## Setup

```bash
pip install torch torchvision Pillow huggingface_hub marimo gradio
```

Credentials are set directly in the config cell of each notebook (no `.env` required for MoLab).

## Training

Notebooks run in [Marimo](https://marimo.io/) on MoLab or any GPU environment with Marimo installed.

Set `worker_id` (0–4) and `hf_token` in the config cell of `distributed_training.py`, then run all cells. Each worker operates independently; synchronization happens automatically via HuggingFace Hub.

## Links

| Resource | Link |
|---|---|
| Live demo (Gradio Space) | [wahib-elbessali/medical-image-gan](https://huggingface.co/spaces/wahib-elbessali/medical-image-gan) |
| Pre-trained checkpoints | [wahib-elbessali/cgan-stylegan2-ada](https://huggingface.co/wahib-elbessali/cgan-stylegan2-ada) |
| Synthetic dataset (12 000 images) | [wahib-elbessali/cgan-stylegan2-ada-synthetic](https://huggingface.co/datasets/wahib-elbessali/cgan-stylegan2-ada-synthetic) |

## References

- Karras et al., *Training Generative Adversarial Networks with Limited Data* (StyleGAN2-ADA), NeurIPS 2020
- Mirza & Osindero, *Conditional Generative Adversarial Nets*, 2014
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
- Lin et al., *Don't Use Large Mini-Batches, Use Local SGD*, ICLR 2020
- Izmailov et al., *Averaging Weights Leads to Wider Optima and Better Generalization*, UAI 2018
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID), NeurIPS 2017
- Binkowski et al., *Demystifying MMD GANs* (KID), ICLR 2018
- Salimans et al., *Improved Techniques for Training GANs* (IS), NeurIPS 2016
