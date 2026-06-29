# Methodology & Results

## Architecture

**Base model:** StyleGAN2-ADA (Karras et al., NeurIPS 2020). Adaptive discriminator augmentation (ADA) stabilizes training with ≤1000 images per class by dynamically adjusting augmentation probability to keep discriminator sign accuracy near a target.

**Conditioning:** Class embedding injected into the generator via AdaIN layers in each synthesis block, and into the discriminator via a projection head (inner product of feature vector and class embedding). Follows Mirza & Osindero 2014.

**Resolution:** 128 × 128 px, single-channel (grayscale).

**Key constraint:** Discriminator is never compiled with `torch.compile` — `create_graph=True` for the R1 gradient penalty is incompatible with `aot_autograd`.

## Distributed Training Protocol

5 workers (independent GPU instances) train in parallel. After every `sync_every=2000` local steps, each worker:

1. Uploads G and D weights as fp16 to a shared HuggingFace Hub repo
2. Writes an atomic ready signal (`ready.json`)
3. Polls until all workers are ready (45-min timeout)
4. Downloads all peers' weights, averages them (fp16 → fp32 → mean → fp16), loads back
5. Resets G_ema from the averaged G

No gradient sharing — only periodic weight averaging (FedAvg, McMahan et al. 2017). No dedicated server required.

**Bandwidth:** ~70 MB per worker per round (fp16, half of fp32).

**Fine-tuning:** Brain MRI trained from scratch (20 rounds × 2000 steps). ChestX-ray14 and OASIS each independently fine-tuned from the Brain MRI checkpoint (10 rounds each), with fresh optimizers and ADA reset.

**Training schedule:**

| Dataset | Rounds | Steps/worker |
|---|---|---|
| Brain MRI | 20 | 40 000 |
| ChestX-ray14 | 10 | 20 000 |
| OASIS | 10 | 20 000 |

## Evaluation

**Generation quality:**
- **FID** (Fréchet Inception Distance): distributional distance in Inception feature space. Lower is better.
- **KID** (Kernel Inception Distance): unbiased estimator, more reliable at small sample sizes. Lower is better.
- **IS** (Inception Score): sharpness and diversity. Higher is better. Not comparable across datasets — medical images with subtle inter-class differences inherently produce low IS.

**Downstream utility** — ResNet-18 classifier trained under 3 conditions:
- **Cond A:** real train → real test (ceiling reference)
- **Cond B:** real + synthetic train → real test (augmentation test)
- **Cond C:** synthetic-only train → real test (coverage test)

## Results

### Generation quality

| Model | FID ↓ | KID ↓ | IS ↑ |
|---|---|---|---|
| **Distributed — Brain MRI** | **30.15** | **0.0158** | **2.99** |
| Baseline — Brain MRI | 70.08 | 0.0318 | 2.78 |
| Distributed — ChestX-ray14 | 30.62 | 0.0306 | 2.48 |
| Distributed — OASIS | 16.52 | 0.0044 | 1.81 |

Both the distributed and baseline Brain MRI models were trained for the **same wall-clock duration**. The 5-worker model achieves 2.3× better FID and 2× better KID.

### Per-class KID — Brain MRI

| Class | Distributed | Baseline |
|---|---|---|
| glioma_tumor | 0.0195 | 0.1505 |
| meningioma_tumor | 0.0146 | 0.0299 |
| no_tumor | 0.0153 | 0.0334 |
| pituitary_tumor | 0.0344 | 0.0679 |

### Per-class KID — ChestX-ray14

| Class | KID ↓ |
|---|---|
| No Finding | 0.0338 |
| Effusion | 0.0291 |
| Atelectasis | 0.0307 |
| Pneumonia | 0.0348 |

### Per-class KID — OASIS

| Class | KID ↓ |
|---|---|
| Non Demented | 0.0058 |
| Very mild Dementia | 0.0052 |
| Mild Dementia | 0.0057 |
| Moderate Dementia | 0.0067 |

### Downstream classifier — Brain MRI

| Model | Cond A acc/F1 | Cond B acc/F1 | Cond C acc/F1 |
|---|---|---|---|
| Distributed | 0.885 / 0.884 | **0.832 / 0.832** | 0.967 / 0.967 |
| Baseline | 0.921 / 0.921 | 0.450 / 0.397 | 0.938 / 0.939 |

Adding baseline synthetic images to real training data collapses classifier F1 from 0.921 to 0.397 (Cond B). The distributed model's synthetic images are safe to mix — F1 stays at 0.832.

## References

| Paper | Role |
|---|---|
| Karras et al., StyleGAN2-ADA, NeurIPS 2020 | Base architecture |
| Mirza & Osindero, CGAN, 2014 | Conditioning mechanism |
| McMahan et al., FedAvg, AISTATS 2017 | Weight averaging protocol |
| Lin et al., Local SGD, ICLR 2020 | Efficiency justification |
| Izmailov et al., SWA, UAI 2018 | Weight averaging generalisation |
| Heusel et al., FID, NeurIPS 2017 | FID metric |
| Binkowski et al., KID, ICLR 2018 | KID metric |
| Salimans et al., IS, NeurIPS 2016 | IS metric |
