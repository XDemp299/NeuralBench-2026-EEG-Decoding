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