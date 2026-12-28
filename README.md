# NeuralBench 2026 | EEG Decoding

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900)
![Domain](https://img.shields.io/badge/Domain-Brain--Computer_Interface-8250DF)

**NeuroAI NeuralBench 2026 — Track 2**

An experimental investigation of deep learning architectures,
EEG signal processing, and cross-subject generalization
for brain-computer interfaces.

## Project Overview

Can a neural network reliably distinguish different mental
tasks from four seconds of brain activity?

This project investigates three-class classification using
41-channel EEG recordings sampled at 120 Hz.

The target mental tasks are:

- Kinesthetic motor imagery
- Mental subtraction
- Word generation

## Research Highlights

| Metric | Result |
|---|---:|
| Best individual validation score | 61.92% |
| Best mean SincShallowNet validation score | 57.01% |
| Matched EEGNet baseline | 47.87% |
| Mean improvement across 12 comparisons | +8.62 pp |
| SincShallowNet comparisons outperforming EEGNet | 12/12 |
| Temporal kernel and filtering comparisons | 45 |

Results are based on local evaluation.
The SincShallowNet experiments reuse six matched EEGNet
baselines across two learning rates.

![Model Performance](figures/sinc_comparison.png)

## My Contributions

- Configured a CUDA-accelerated deep learning environment.
- Conducted controlled EEG classification experiments.
- Evaluated EEGNet, Conformer, and SincShallowNet.
- Investigated resting-state self-supervised pretraining.
- Analyzed temporal convolution and frequency filtering.
- Implemented training checkpoints and evaluation checks.
- Investigated discrepancies between validation and
  held-out performance.

## Repository Structure

| Directory | Contents |
|---|---|
| [experiments](experiments/) | Training and visualization scripts |
| [results](results/) | Quantitative experimental records |
| [figures](figures/) | Performance visualizations |

## Technical Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop |
| Operating System | Ubuntu 24.04 / WSL2 |
| Framework | PyTorch |
| Language | Python |
| EEG Framework | Braindecode |
| Benchmark | NeuralBench |

---
