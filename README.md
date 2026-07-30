# Task 20 – Build and Train a Simple Feedforward Neural Network on MNIST

**PKCERT AI & Software Development Internship**
**Difficulty:** Hard | **Marks:** 100

## Overview

This task assembles the `nn.Module` / autograd network design from Task 18 and the
from-scratch training-loop mechanics from Task 19 into a single, complete, end-to-end
training pipeline on **MNIST**. The network itself is intentionally simple (fully
connected layers only, no convolutions) — the graded emphasis is engineering and
evaluation rigor.

## Dataset

**MNIST** (60,000 train + 10,000 test, 28×28 grayscale digit images, 10 classes),
loaded via `torchvision.datasets.MNIST`. The official 60k training set is further split
into **50,000 train / 10,000 validation**, with the official 10,000-image test set held
out completely separately — a genuine three-way split, not just train/test.

## What's in this notebook (`Task20_MNIST_Feedforward.ipynb`)

| Part | Contents |
|---|---|
| **A – Data Pipeline & Preprocessing** | 50k/10k/10k split (seed=42), train-only normalization stats with a data-leakage explanation, flatten shape sanity checks, sample-batch visualization, per-split class-balance check |
| **B – Model Architecture & Design** | `784 → 256 → 64 → 10` fully connected `nn.Module`, width justification, ReLU-vs-sigmoid/tanh gradient-saturation math, numeric proof that logits+`CrossEntropyLoss` ≡ softmax+`NLLLoss`, log-sum-exp stability explanation, hand-calculated parameter count verified against `numel()` |
| **C – Training, Evaluation & Experiments** | Adam training loop (lr=1e-3, batch=64, 15 epochs) with per-epoch train/val loss + val accuracy tracking, loss/accuracy plot, overfitting-onset epoch, final test accuracy/precision/recall/F1, confusion matrix with confused-pair analysis, a controlled hidden-width ablation (128 vs 256 units), save/reload prediction-parity check |
| **D – Analysis & Documentation** | Results table, figure interpretations, reflection on the ablation finding, a real implementation bug encountered + fixed while building the pipeline, full reproducibility record (versions, seed, hyperparameters) |

## Headline results (this run, seed=42)

- **Test accuracy:** 97.99% (precision/recall/F1 macro ≈ 0.980)
- **Overfitting onset:** validation loss is lowest at epoch 6; training loss keeps
  falling afterward while validation loss creeps back up
- **Most confused pair:** true `3` predicted as `9` (12 instances), asymmetric — the
  reverse direction (`9`→`3`) never occurred in this run
- **Ablation (hidden-layer-1 width, 128 vs 256, all else fixed):** +0.68 percentage
  points test accuracy for the wider layer — a small gain, discussed in Part D as a
  capacity-saturation effect rather than a representation limitation
- **Save/reload check:** predictions from the reloaded `state_dict` match the original
  model exactly on a held-out batch

## Files

- `Task20_MNIST_Feedforward.ipynb` — the executed notebook (all 20 code cells ran with
  zero errors)
- `sample_batch.png`, `class_distribution.png`, `loss_accuracy_curves.png`,
  `confusion_matrix.png` — figures generated and referenced in Part D
- `mnist_feedforward.pt` — saved model `state_dict` from the final trained network

## Reproducibility

- PyTorch 2.13.0, torchvision 0.28.0
- Random seed 42 (Python `random`, NumPy, and `torch` all seeded)
- Optimizer: Adam, lr=1e-3, batch size 64, 15 epochs
- Normalization: mean=0.1307, std=0.3082 (computed from the 50,000-image training
  split only)

*Note: MNIST's default download hosts (`yann.lecun.com`, the ossci-datasets S3 bucket)
were unreachable from the notebook's sandbox network, so the raw idx-ubyte files were
sourced from a GitHub-hosted mirror instead and checksum-verified against
torchvision's expected MD5s before use — the data is bit-for-bit identical to the
official release.*
