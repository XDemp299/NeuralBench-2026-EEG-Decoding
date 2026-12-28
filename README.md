# NeuralBench 2026 – EEG Decoding

## Overview

This repository documents my participation in Track 2 of the
NeuroAI NeuralBench 2026 competition, focusing on EEG signal
classification and cross-subject generalization.

## Research Objectives

- Investigate deep learning architectures for EEG classification.
- Evaluate model generalization across participant splits.
- Explore signal preprocessing and data augmentation strategies.
- Assess training stability across multiple random seeds.

## Technical Environment

- Python
- PyTorch
- NVIDIA CUDA
- NVIDIA GeForce RTX 5070 Laptop GPU
- Ubuntu 24.04 (WSL2)

## Experiment 01 — Model Architecture Comparison

Three model configurations were evaluated across three
validation splits using an official-style evaluation metric.

| Model | Split 1 | Split 2 | Split 3 | Mean |
|-------|---------|---------|---------|------|
| EEGNet | 48.06% | 44.02% | 54.59% | **48.89%** |
| Conformer | 43.36% | 43.26% | 50.41% | 45.68% |
| Mixed50 | 44.41% | 45.61% | 50.63% | 46.89% |

### Key Findings

- EEGNet consistently outperformed Conformer across all three splits.
- EEGNet achieved a 3.21 percentage point improvement over
  Conformer on average.
- Mixed50 achieved the highest score on Split 2.
- Performance varied across participant splits, highlighting
  the challenge of cross-subject generalization.

All reported scores are local validation results and do not
represent official competition leaderboard scores.

[View experiment results](results/model_comparison.csv)

## Experiment 02 — SincShallowNet Evaluation

### Experimental Design

- 3 participant splits
- 2 random seeds (33, 34)
- 2 learning rates (0.0003, 0.001)
- 12 experimental runs
- Matched EEGNet baselines

### Results

![SincShallowNet vs EEGNet](figures/sinc_comparison.png)

| Model | Mean Validation Score | Improvement (pp) |
|---|---:|---:|
| EEGNet | 47.87% | — |
| SincShallowNet (LR=0.0003) | 55.98% | +8.11 |
| SincShallowNet (LR=0.001) | 57.01% | +9.13 |

### Key Findings

- SincShallowNet outperformed matched EEGNet baselines
  in all 12 comparisons.
- The average improvement was 8.62 percentage points.
- The highest individual validation score reached 61.92%.
- A learning rate of 0.001 achieved the highest mean
  validation score among the tested configurations.

These results support further investigation of
learnable frequency-selective filters for EEG decoding.

[View detailed experimental results](results/sincshallow_comparison.csv)

## Training Implementation

[View SincShallowNet training source code](experiments/sinc_screen_v1.py)

### Implementation Features

- GPU-accelerated training with PyTorch
- Deterministic random seed configuration
- Automatic checkpointing every 5 epochs
- Training interruption recovery
- Single-sample inference validation
- Automated gradient and checkpoint tests
- Official evaluation metric integration

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 50 |
| Random Seeds | 33, 34 |
| Learning Rates | 0.0003, 0.001 |
| Participant Splits | 3 |
| Total Runs | 12 |
| Python | 3.12.3 |
| GPU | NVIDIA RTX 5070 Laptop |
| PyTorch | 2.15.0+cu132 |

### Reproducibility

The training script was developed in Ubuntu under WSL2.

Full reproduction requires the original competition dataset,
preprocessed training metadata, cached baseline predictions,
and official evaluation utilities.

These resources are not included in this repository.

[Official Competition Repository](https://github.com/neural-interfaces26/2026-competition)

## Experiment 03 — Resting-State EEG Pretraining

### Research Question

Can masked-reconstruction pretraining on resting-state EEG
improve downstream EEG classification?

### Experimental Design

- Backbone: EEGNet
- Resting-state EEG windows: 736
- Pretraining epochs: 33
- Classification epochs: 33
- Paired random seeds: 33, 34, 35

### Best Validation Results

| Seed | Random Initialization | Pretrained | Change (pp) |
|---|---:|---:|---:|
| 33 | 40.89% | 43.30% | +2.42 |
| 34 | 48.33% | 45.38% | -2.95 |
| 35 | 40.05% | 46.96% | +6.91 |
| Mean | 43.09% | 45.21% | +2.13 |

### Findings and Limitations

Pretraining improved peak validation performance in two
of three paired runs. However, mean local test-session
balanced accuracy decreased from 31.87% to 31.43%.

The results suggest that validation improvements did not
consistently translate into better generalization.
Additional participant splits and random seeds would be
needed to establish a reliable benefit.

[Paired validation results](results/resting_pretraining.csv)

[Full experiment summary](results/resting_summary.csv)

## Experiment 04 - Temporal Kernel and High-Pass Filtering

### Experimental Design

- Architecture: EEGNet
- Sampling rate: 120 Hz
- Training epochs: 100
- Participant splits: 3
- Random seeds: 33-37
- Primary metric: Mean validation score over epochs 62-66

### Results

| Configuration | Validation Score | Change (pp) |
|---|---:|---:|
| Kernel 64 | 47.03% | Baseline |
| Kernel 32 | 47.72% | +0.69 |
| Kernel 128 | 46.85% | -0.18 |
| Kernel 32 + 2 Hz High-Pass | 39.39% | -8.34 vs Kernel 32 |

### Findings

The shorter temporal kernel produced a modest improvement
in 10 of 15 paired comparisons.

Applying a 2 Hz high-pass filter reduced validation
performance in 13 of 15 paired comparisons.

Potential explanations include the removal of informative
low-frequency components and window-boundary artifacts.
Further experiments are required to distinguish these effects.

Kernel length changes also affect parameter count,
which limits causal interpretation.

### Experiment Records

- [Kernel 32](results/kernel32.csv)
- [Kernel 128](results/kernel128.csv)
- [High-Pass Filtering](results/highpass2.csv)

## EEGNet Training Pipelines

The following scripts document the progressive development
of my EEGNet training pipeline.

| Script | Purpose |
|---|---|
| [duration100](experiments/duration100_experiment.py) | Extend training to 100 epochs |
| [wider100](experiments/wider100_experiment.py) | Evaluate increased network width |
| [kernel128](experiments/kernel128_experiment.py) | Investigate longer temporal kernels |

### Experimental Controls

- Three participant splits
- Five random seeds (33–37)
- 100 training epochs per run
- Automated training and validation curve logging
- Paired performance comparisons

### Execution Order

1. duration100_experiment.py
2. wider100_experiment.py
3. kernel128_experiment.py

Each stage depends on outputs from the preceding experiment.

### Reproduction Requirements

These archived scripts use CUDA and the original WSL
directory structure. Running them requires the competition
dataset and 15 resolved configurations from an earlier
dropout experiment, which are not included in this repository.

Local paths must be adapted before execution.
