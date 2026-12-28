# NeuralBench 2026 | EEG decoding

**Track 2 · Brain-computer interfaces**  /  [Competition](https://github.com/neural-interfaces26/2026-competition)  /  [Training code](experiments/sinc_screen_v1.py)  /  [Validation records](results/)

Can four seconds of EEG distinguish imagined movement, mental subtraction and word generation across participants? I compared neural networks, covariance features and pretrained representations using 41 channels sampled at 120 Hz.

## Main results

With five models per ensemble, SincShallowNet scored **58.90%** against **48.68%** for EEGNet. It improved on all three participant splits. The [five-seed comparison](results/sinc_split_summary.csv) covers both architecture and training choices.

![Five ensembles compared across three splits. HeadNorm scored 60.89% pooled and the log-variance blend scored 61.34%.](figures/ensemble_comparison.png)

**Why keep HeadNorm?** Adding five log-variance models increased the parameter count from 97,950 to 146,925. The [pooled gain](results/deployment_comparison.csv) was 0.44 percentage points, below the 0.50-point threshold. Split 3 fell by 1.08 points. I kept the ten-model ensemble as the default.

**How to read the scores.** Each participant-session-context cell contributes equally to pooled balanced accuracy. The splits contain 8, 4 and 4 cells. Experiments 01 and 13 give each split equal weight, which explains the 48.89% EEGNet average there. These are local development results on reused participants. No hidden-test ranking is claimed.

## Experiment index

| | | |
|---|---|---|
| [01 · Model comparison](#experiment-01---model-architecture-comparison) | [02 · Sinc screening](#experiment-02---sincshallownet-evaluation) | [03 · Resting-state pretraining](#experiment-03---resting-state-eeg-pretraining) |
| [04 · Kernels and filtering](#experiment-04---temporal-kernel-and-high-pass-filtering) | [05 · Five-seed confirmation](#experiment-05---multi-seed-confirmation-and-ensemble-evaluation) | [06 · Multi-scale ensemble](#experiment-06---multi-scale-sincshallownet-ensemble) |
| [07 · HeadNorm](#experiment-07---classifier-head-regularization) | [08 · Log-variance pooling](#experiment-08---log-variance-feature-extraction) | [09 · Riemannian features](#experiment-09---riemannian-geometry-and-filter-bank-classification) |
| [10 · REVE transfer](#experiment-10---eeg-foundation-model-transfer-learning) | [11 · Online alignment](#experiment-11---online-euclidean-alignment) | [12 · Signal diagnostics](#experiment-12---eeg-signal-diagnostics-and-error-analysis) |
| [13 · Amplitude scaling](#experiment-13---random-amplitude-augmentation) | [14 · Ablations](#experiment-14---model-optimization-and-ablation-studies) | [15 · Package validation](#experiment-15---model-packaging-and-deployment-validation) |

## Reproduce the comparison

From the repository root, run the following in a Python environment with NumPy, pandas and Matplotlib installed.

```bash
python experiments/ensemble_comparison.py
```

The [plotting script](experiments/ensemble_comparison.py) reads the published CSVs and regenerates the figure without EEG recordings, model weights or a GPU.

**Training environment.** I used Python 3.12, PyTorch, Braindecode and CUDA on an RTX 5070 Laptop GPU under Ubuntu 24.04 in WSL2. The [training scripts](experiments/) preserve the original paths. Full training requires the competition data, evaluation utilities, earlier configurations and cached artifacts. The [dependencies](requirements.txt) alone are insufficient.

---

## Experiment 01 - Model Architecture Comparison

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

These scores are local validation results. The mean weights each split equally.

[View experiment results](results/model_comparison.csv)

## Experiment 02 - SincShallowNet Evaluation

### Experimental Design

- 3 participant splits
- 2 random seeds (33, 34)
- 2 learning rates (0.0003, 0.001)
- 12 experimental runs
- Matched EEGNet baselines

### Results

![SincShallowNet and EEGNet by split and seed](figures/sinc_comparison.png)


| Model | Mean Validation Score | Improvement (pp) |
|---|---:|---:|
| EEGNet | 47.87% | - |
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

### SincShallowNet training implementation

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

## Experiment 03 - Resting-State EEG Pretraining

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

### EEGNet training pipelines

The following scripts document the progressive development
of my EEGNet training pipeline.

| Script | Purpose |
|---|---|
| [duration100](experiments/duration100_experiment.py) | Extend training to 100 epochs |
| [wider100](experiments/wider100_experiment.py) | Evaluate increased network width |
| [kernel128](experiments/kernel128_experiment.py) | Investigate longer temporal kernels |

### Experimental Controls

- Three participant splits
- Five random seeds (33-37)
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

## Experiment 05 - Multi-Seed Confirmation and Ensemble Evaluation

### Objective

Determine whether the performance improvements observed
in Experiment 02 persist across additional random seeds.

### Experimental Design

- Architecture: SincShallowNet
- Learning rate: 0.001
- Training epochs: 50
- Participant splits: 3
- Random seeds: 33-37
- Previously completed runs reused: 6
- Additional training runs: 9
- Total paired comparisons: 15

### Individual Seed Results

| Seed | EEGNet | SincShallowNet | Gain (pp) |
|---|---:|---:|---:|
| 33 | 47.58% | 56.08% | +8.50 |
| 34 | 48.23% | 58.60% | +10.37 |
| 35 | 46.49% | 58.24% | +11.75 |
| 36 | 48.96% | 55.80% | +6.84 |
| 37 | 47.50% | 57.55% | +10.05 |

### Five-Model Ensemble Results

| Split | EEGNet | SincShallowNet | Gain (pp) |
|---|---:|---:|---:|
| 1 | 48.06% | 59.60% | +11.54 |
| 2 | 44.02% | 56.10% | +12.08 |
| 3 | 54.59% | 60.29% | +5.70 |
| Pooled | 48.68% | 58.90% | +10.21 |

Ensemble predictions were generated by averaging class
probabilities across five independently seeded models.

The pooled score averages balanced accuracy across
16 subject-session-context evaluation cells.

### Findings

- All five seeds showed positive aggregate gains.
- The three additional seeds achieved a mean paired
  improvement of 9.55 percentage points.
- The five-model SincShallowNet ensemble outperformed
  the EEGNet ensemble across all three splits.

### Limitations

Additional random seeds evaluate sensitivity to training
randomness. The same development participants were reused,
so these results do not establish generalization to
previously unseen evaluation cohorts.

The training recipes also differ between architectures.

### Source Code and Results

- [Confirmation pipeline](experiments/sinc_confirm_v1.py)
- [Seed-level results](results/sinc_seed_summary.csv)
- [Split-level results](results/sinc_split_summary.csv)
- [Ensemble comparison](results/sinc_ensemble_summary.csv)
- [All paired runs](results/sinc_paired_runs.csv)

The confirmation pipeline depends on the original screening
directory, cached predictions, checkpoints and experiment
metadata from Experiment 02.

## Experiment 06 - Multi-Scale SincShallowNet Ensemble

### Objective

Investigate whether combining temporal filters of different
lengths improves EEG classification performance.

### Ensemble Architecture

| Component | Models | Weight |
|---|---:|---:|
| SincShallowNet (Kernel 33) | 5 | 50% |
| SincShallowNet (Kernel 65) | 5 | 50% |

Class probabilities were averaged within each kernel
group and combined using equal weights.

### Results

| Split | Single-Scale | Multi-Scale | Gain (pp) |
|---|---:|---:|---:|
| 1 | 59.60% | 60.91% | +1.31 |
| 2 | 56.10% | 58.99% | +2.89 |
| 3 | 60.29% | 60.29% | -0.001 |
| Pooled | 58.90% | 60.27% | +1.38 |

### Package Validation

| Check | Result |
|---|---|
| Ensemble members | 10 |
| Total parameters | 97,950 |
| Validation windows | 766 |
| Prediction mismatches | 0 |
| Maximum probability difference | 0.0 |
| Streaming interface | Passed |
| Copy and reset behavior | Passed |
| Model state preservation | Passed |

### Findings and Limitations

The multi-scale ensemble improved pooled validation
performance by 1.38 percentage points.

Ten of fifteen matched seed-level comparisons improved.
The largest improvement occurred on Split 2.

The ensemble size increased from five to ten models.
Further controlled experiments would be required to
isolate the contribution of temporal scale diversity.

Package validation was conducted locally on Split 1.

### Source Code and Results

- [Ensemble implementation](experiments/build_sinc_multiscale_v1.py)
- [Validation summary](results/multiscale_summary.csv)
- [Paired comparisons](results/multiscale_paired_runs.csv)
- [Package validation](results/multiscale_package_check.json)

The implementation requires original model checkpoints,
cached predictions, competition utilities and metadata.

## Experiment 07 - Classifier Head Regularization

### Objective

Investigate whether constraining classifier weights can
improve validation performance without increasing model size.

### Method

An L2 max-norm constraint was applied to each row of the
final classification layer after every optimizer update.

$$
w_i \leftarrow \frac{w_i}{\max(1,\|w_i\|_2)}
$$

Bias parameters were left unchanged.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 50 |
| Batch size | 64 |
| Gradient clipping | 1.0 |
| Maximum classifier weight norm | 1.0 |
| Random seeds | 33-37 |
| Participant splits | 3 |
| Additional training runs | 15 |

### Ensemble Comparison

| Configuration | Members | Score | Gain (pp) |
|---|---:|---:|---:|
| Original Multi-Scale | 10 | 60.27% | Baseline |
| Replace Kernel-33 Models | 10 | 60.89% | +0.62 |
| Add Regularized Models | 15 | 60.31% | +0.03 |

### Split-Level Results

| Split | Original | Regularized | Gain (pp) |
|---|---:|---:|---:|
| 1 | 60.91% | 61.64% | +0.73 |
| 2 | 58.99% | 58.69% | -0.30 |
| 3 | 60.29% | 61.60% | +1.32 |

### Findings

Replacing the five original Kernel-33 models with
regularized counterparts produced the highest pooled
validation score among the three configurations.

The selected ensemble retained 97,950 parameters
and improved performance in two of three splits.

Increasing ensemble size to fifteen models provided
only a marginal improvement over the original baseline.

### Limitations

The observed improvement was modest and varied across
participant splits. Repeated use of development participants
limits conclusions about unseen-subject generalization.

### Source Code and Results

- [Regularization implementation](experiments/sinc_headnorm_v1.py)
- [Experimental protocol](results/headnorm_protocol.json)
- [Split-level results](results/headnorm_summary.csv)
- [Paired comparisons](results/headnorm_paired_runs.csv)
- [Regularization controls](results/headnorm_control.csv)

The archived training script depends on the original
LogVariance experiment module, competition utilities,
cached predictions and previous experiment metadata.

## Experiment 08 - Log-Variance Feature Extraction

### Objective

Investigate whether temporal variance aggregation can
improve EEG feature extraction and ensemble performance.

### Method

Inspired by the variance aggregation approach in
[FBCNet](https://arxiv.org/abs/2104.01233), this experiment
modified the SincShallowNet architecture by replacing
ELU activation and average pooling with identity activation
and logarithmic variance pooling.

$$
y = \log\left(\max\left(\frac{1}{N}
\sum_{i=1}^{N}(x_i-\mu)^2,\epsilon\right)\right)
$$

### Experimental Configuration

| Parameter | Value |
|---|---|
| Pooling window | 55 |
| Pooling stride | 12 |
| Numerical stability threshold | 1e-6 |
| Trainable parameters per model | 9,795 |
| Training epochs | 50 |
| Learning rate | 0.001 |
| Random seeds | 33-37 |
| Additional training runs | 15 |

### Results

| Configuration | Models | Score | Gain (pp) |
|---|---:|---:|---:|
| Original Multi-Scale | 10 | 60.27% | Baseline |
| Log-Variance Only | 5 | 57.01% | -3.26 |
| Three-Group Ensemble | 15 | 60.70% | +0.42 |

### Findings

The Log-Variance models underperformed the original
Kernel-33 models in 14 of 15 matched comparisons.

Combining Log-Variance predictions with the existing
multi-scale ensemble produced a modest improvement,
suggesting potential complementary information.

However, the improvement fell below the predefined
0.5 percentage point advancement threshold.

The original multi-scale ensemble was retained
at this stage of development.

### Limitations

The combined ensemble increased model count by 50%.
Repeated development-set evaluation also introduces
potential selection bias.

### Source Code and Results

- [Log-Variance implementation](experiments/sinc_logvariance_v1.py)
- [Experimental protocol](results/logvar_protocol.json)
- [Validation summary](results/logvar_summary.csv)
- [Paired comparisons](results/logvar_paired_runs.csv)
- [Architecture controls](results/logvar_control.csv)
- [Model selection decision](results/logvar_decision.json)

The archived implementation depends on additional training
utilities, cached data and the original competition environment.

## Experiment 09 - Riemannian Geometry and Filter-Bank Classification

### Objective

Investigate whether covariance-based EEG representations
can provide complementary information to deep learning models.

### Signal Processing

Each 41-channel EEG window was decomposed into four
frequency bands using fourth-order Butterworth filters.

| Frequency Band | Range |
|---|---|
| Theta | 4-8 Hz |
| Alpha | 8-13 Hz |
| Beta | 13-30 Hz |
| Low Gamma | 30-45 Hz |

### Mathematical Representation

For each frequency band, a 41-by-41 covariance matrix
was estimated using Oracle Approximating Shrinkage (OAS).

The covariance matrices were normalized and mapped
into a Riemannian tangent space.

The reference geometric mean was estimated exclusively
from training data to prevent validation leakage.

Each frequency band contributed 861 tangent-space
features and one logarithmic power-related feature.

$$
D = 4 \times \left(\frac{41 \times 42}{2}+1\right)
= 3448
$$

### Classification Pipeline

- Filter-bank signal decomposition
- OAS covariance estimation
- Riemannian tangent-space projection
- Training-only feature standardization
- L2-regularized multinomial logistic regression

### Experimental Configuration

| Parameter | Value |
|---|---|
| Input channels | 41 |
| Samples per window | 480 |
| Feature dimensions | 3,448 |
| Participant splits | 3 |
| Regularization settings | 5 |
| Total classifier fits | 15 |

### Hyperparameter Evaluation

| C | Riemannian Only | Sinc 75% + Riemannian 25% |
|---|---:|---:|
| 0.0001 | 45.06% | 60.71% |
| 0.001 | 47.32% | 60.44% |
| 0.01 | 46.69% | 59.97% |
| 0.1 | 46.68% | 59.45% |
| 1.0 | 46.49% | 59.31% |

### Findings

The best standalone Riemannian classifier achieved
47.32% local validation performance.

The best blended candidate achieved 60.71%,
approximately 0.18 percentage points below the
existing HeadNorm ensemble.

The existing ensemble was therefore retained.

### Limitations

The five regularization settings represent hyperparameter
screening rather than independent experimental replications.

Development participants were reused across experiments,
limiting conclusions about generalization.

### Source Code and Results

- [Riemannian classification pipeline](experiments/riemann_filterbank_v1.py)
- [Experimental protocol](results/riemann_protocol.json)
- [Validation results](results/riemann_summary.csv)
- [Model selection decision](results/riemann_decision.json)

The archived pipeline requires the original EEG data,
HeadNorm packaging utilities and reference model artifacts.

## Experiment 10 - EEG Foundation Model Transfer Learning

### Objective

Evaluate whether pretrained EEG representations can
improve downstream classification performance compared
with the existing SincShallowNet ensemble.

### Pretrained Model

- Model: REVE Base
- Pretrained parameters: 69,189,632
- Architecture: Transformer-based EEG encoder
- [Pretrained model](https://huggingface.co/brain-bzh/reve-base)
- [Reference paper](https://arxiv.org/abs/2510.21585)

### Signal Preprocessing

- Resampling from 120 Hz to 200 Hz
- Per-channel Z-score normalization
- Amplitude clipping at +/-15 standard deviations
- Temporal patch extraction
- Electrode position mapping

### Transfer Learning Strategies

#### Linear Probing

The pretrained encoder was frozen while a downstream
classification head was trained on the target EEG dataset.

#### Partial Fine-Tuning

The final two Transformer blocks were unfrozen while
the first twenty blocks remained frozen.

Separate learning rates were applied to the pretrained
layers and classification head.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Classification head learning rate | 0.001 |
| Transformer learning rate | 0.00001 |
| Weight decay | 0.01 |
| Micro-batch size | 8 |
| Effective batch size | 64 |
| Training epochs | 30 |
| Participant splits | 3 |
| Random seed | 33 |
| Total training runs | 6 |

### Results

| Configuration | Validation Score |
|---|---:|
| REVE Linear Probing | 47.01% |
| REVE Partial Fine-Tuning | 48.09% |
| Linear Probing + Sinc (50:50) | 50.53% |
| Partial Fine-Tuning + Sinc (50:50) | 51.77% |
| Existing HeadNorm Ensemble | 60.89% |

### Engineering Validation

- Strict pretrained weight loading
- Frozen encoder feature caching
- Cached feature integrity verification
- Window-independent preprocessing
- Model state preservation during inference
- Numerical equivalence checks between full and split encoders

All three participant splits recorded zero maximum
difference during the encoder equivalence checks.

### Findings and Limitations

Partial fine-tuning improved standalone validation
performance over linear probing by 1.08 percentage points.

Neither transfer learning strategy surpassed the
existing SincShallowNet ensemble.

The experiment used a single random seed and a limited
fine-tuning budget. Broader conclusions about foundation
model performance would require additional experiments.

### Source Code and Results

- [Transfer learning implementation](experiments/reve_transfer_screen_v1.py)
- [Experimental protocol](results/reve_protocol.json)
- [Validation summary](results/reve_summary.csv)
- [Model selection decision](results/reve_decision.json)
- [Encoder verification example](results/reve_encoder_check.json)

Pretrained weights are excluded from this repository.
The archived implementation requires the original competition
environment, cached predictions and supporting experiment files.

## Experiment 11 - Online Euclidean Alignment

### Objective

Investigate whether online covariance alignment can reduce
cross-subject distribution differences and improve EEG
classification performance.

### Mathematical Background

Euclidean Alignment transforms EEG signals using the
inverse square root of a reference covariance matrix.

$$
\widetilde{X} = R^{-1/2}X
$$

The experimental implementation incorporated covariance
regularization, online reference updates and scalar
amplitude restoration estimated from training data.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Backbone | EEGNet |
| Temporal kernel | 32 |
| Training epochs | 100 |
| Participant splits | 3 |
| Random seed | 33 |
| Prior windows | 10 |
| Covariance shrinkage | 0.1 |
| Relative eigenvalue floor | 1e-6 |
| Alignment state | Participant and session |

### Matched Control Design

A dedicated raw-signal control was introduced to account
for changes in the data-loading pipeline.

The following conditions were matched:

- Initial model weights
- Random seed
- Training configuration
- Participant splits
- Data loader worker settings
- Training duration

### Results

| Split | Raw Control | Online EA | Change (pp) |
|---|---:|---:|---:|
| 1 | 46.00% | 40.59% | -5.41 |
| 2 | 43.20% | 43.43% | +0.24 |
| 3 | 51.98% | 44.23% | -7.75 |
| Mean | 47.06% | 42.75% | -4.31 |

### Findings

Online Euclidean Alignment reduced mean validation
performance by 4.31 percentage points.

The matched raw-signal control also differed from the
historical baseline by up to 1.61 percentage points,
highlighting the importance of controlling implementation
changes during experimental comparisons.

### Limitations

This screening experiment used one random seed across
three participant splits.

Additional experiments would be required to investigate
the effects of covariance estimation, regularization
strength and temporal adaptation.

### Source Code and Results

- [Training pipeline](experiments/online_ea_train.py)
- [Matched control implementation](experiments/online_ea_raw_control.py)
- [Experimental comparison](results/online_ea_comparison.csv)
- [Alignment protocol](results/online_ea_protocol.json)
- [Control configuration](results/online_ea_control.json)

The archived training scripts require precomputed aligned
EEG windows, baseline configurations and official
competition evaluation utilities.

## Experiment 12 - EEG Signal Diagnostics and Error Analysis

### Objective

Investigate whether EEG signal characteristics are
associated with classification errors across participant
splits.

### Dataset Overview

| Metric | Count |
|---|---:|
| Training and validation window records | 5,700 |
| Prediction records | 7,620 |
| Participant splits | 3 |
| Random seeds | 5 |

Records include repeated observations across experimental
splits and random seeds.

### Signal Characteristics

The analysis examined:

- Root mean square (RMS) amplitude
- Peak-to-peak amplitude
- Relative delta-band power
- Flat-channel detection
- Low-amplitude channel detection
- Prediction confidence

### Frontal RMS Amplitude

$$
RMS = \sqrt{\frac{1}{N}\sum_{i=1}^{N}x_i^2}
$$

| Split | Correct Median (uV) | Incorrect Median (uV) |
|---|---:|---:|
| 1 | 52.46 | 54.62 |
| 2 | 20.89 | 22.60 |
| 3 | 54.47 | 49.20 |

### Prediction Confidence

| Split | Correct Median | Incorrect Median |
|---|---:|---:|
| 1 | 63.79% | 55.98% |
| 2 | 63.81% | 60.16% |
| 3 | 63.75% | 55.48% |

### Findings

Incorrect predictions exhibited higher median frontal
RMS amplitude in Splits 1 and 2, while Split 3 exhibited
the opposite pattern.

Correct predictions showed higher median confidence
across all three splits.

No exactly flat or very-low-amplitude channels were
flagged under the existing diagnostic criteria.

These observations suggest that amplitude alone may
be insufficient as a universal signal rejection criterion.

### Limitations

The analysis is descriptive and does not establish
causality. Repeated predictions on the same EEG windows
are statistically dependent.

### Source Code and Results

- [Diagnostic analysis](experiments/signal_diagnostics.py)
- [Error analysis](results/signal_error_analysis.csv)
- [Signal quality summary](results/signal_quality_summary.csv)

The analysis script requires the original window-level
diagnostic records, which are excluded from this repository.

## Experiment 13 - Random Amplitude Augmentation

### Objective

Evaluate whether random amplitude scaling improves
robustness to variations in EEG signal magnitude.

### Method

Each training window was multiplied by a randomly
sampled scalar.

$$
X_{aug} = \alpha X,\quad \alpha \sim U(0.8,1.2)
$$

Validation signals remained unchanged.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Backbone | EEGNet |
| Temporal kernel | 32 |
| Scaling range | 0.8-1.2 |
| Training epochs | 100 |
| Participant splits | 3 |
| Random seeds | 33-37 |
| Paired comparisons | 15 |

Initial model weights were matched across conditions.

### Results

| Evaluation | Baseline | Augmented | Change (pp) |
|---|---:|---:|---:|
| Individual model mean | 47.87% | 47.92% | +0.05 |
| Five-model ensemble mean | 48.89% | 48.58% | -0.31 |

### Ensemble Results by Split

| Split | Baseline | Augmented | Change (pp) |
|---|---:|---:|---:|
| 1 | 48.06% | 47.65% | -0.41 |
| 2 | 44.02% | 44.28% | +0.26 |
| 3 | 54.59% | 53.81% | -0.78 |

Scores are unweighted means across the corresponding
runs or splits, evaluated at epoch 100.

### Findings

Eight of fifteen individual comparisons showed improvement.

The average individual improvement was approximately
0.05 percentage points, while ensemble performance
decreased by 0.31 percentage points.

The tested augmentation strategy provided no consistent
validation benefit under this configuration.

### Experiment Records

- [Paired comparisons](results/augmentation_paired.csv)
- [Ensemble evaluation](results/augmentation_ensemble.csv)
- [Training diagnostics](results/augmentation_training.csv)

## Experiment 14 - Model Optimization and Ablation Studies

### Objective

Evaluate whether additional regularization, normalization
and architectural modifications improve the existing
multi-scale HeadNorm ensemble.

### Baseline Configuration

- Five constrained Kernel-33 models
- Five original Kernel-65 models
- Equal probability averaging
- 97,950 total parameters
- 60.89% pooled validation performance

### 14.1 Channel Masking

Four of the 41 EEG channels were randomly selected
and zeroed during training.

Each training window received an independent mask,
which remained constant across its temporal dimension.

No masking was applied during inference.

### 14.2 Batch Normalization Recalibration

Batch normalization statistics were recomputed using
the original training data.

Trainable weights remained unchanged.

The following configurations were evaluated:

- Short-kernel branch recalibration
- Long-kernel branch recalibration
- Both branches recalibrated

### 14.3 Extended Temporal Kernels

The Kernel-65 branch was replaced with Kernel-129
models to investigate longer temporal receptive fields.

The paired models retained identical trainable
parameter counts.

### 14.4 Dual-Branch Classifier Regularization

The classifier max-norm constraint was extended
to both temporal kernel branches.

This experiment evaluated whether regularization
benefits transferred across temporal scales.

### Results

| Configuration | Score | Change (pp) |
|---|---:|---:|
| Original HeadNorm | 60.89% | Baseline |
| Channel Masking | 60.25% | -0.64 |
| BN Recalibration (Short) | 60.56% | -0.33 |
| BN Recalibration (Long) | 60.69% | -0.20 |
| BN Recalibration (Both) | 60.69% | -0.20 |
| Kernel 129 Replacement | 60.24% | -0.66 |
| Dual-Branch HeadNorm | 60.37% | -0.52 |

### Findings

None of the evaluated modifications improved pooled
validation performance over the existing ensemble.

Extending classifier regularization to both branches
reduced performance despite its earlier benefit on
the shorter temporal branch.

Increasing temporal kernel length also failed to
produce a consistent improvement.

The original ten-model HeadNorm ensemble was retained.

### Limitations

These experiments used previously evaluated development
participants. Small performance differences should be
interpreted cautiously.

### Source Code and Results

| Experiment | Implementation | Results |
|---|---|---|
| Channel Masking | [Code](experiments/sinc_channelmask_v1.py) | [CSV](results/channelmask_summary.csv) |
| BN Recalibration | [Code](experiments/sinc_bn_recalibrate_v1.py) | [CSV](results/bn_recalibrate_summary.csv) |
| Kernel 129 | [Code](experiments/sinc_kernel129_v1.py) | [CSV](results/kernel129_summary.csv) |
| Dual HeadNorm | [Code](experiments/sinc_headnorm65_v1.py) | [CSV](results/headnorm65_summary.csv) |

[Shared model packaging utilities](experiments/build_sinc_headnorm_v1.py)

The archived scripts require original checkpoints,
experiment metadata and competition evaluation utilities.

## Experiment 15 - Model Packaging and Deployment Validation

### Objective

Evaluate model packaging, streaming inference consistency
and the trade-off between predictive performance and
model complexity.

### Final Candidate Comparison

| Metric | Default Ensemble | Extended Ensemble |
|---|---:|---:|
| Model count | 10 | 15 |
| Parameters | 97,950 | 146,925 |
| Development score | 60.89% | 61.34% |
| Archive size | 393.7 KB | 649.2 KB |
| Parameter increase | Baseline | 50% |
| Performance gain | Baseline | +0.44 pp |

### Extended Ensemble Architecture

| Component | Members | Weight |
|---|---:|---:|
| Kernel-33 HeadNorm | 5 | 37.5% |
| Kernel-65 | 5 | 37.5% |
| Log-Variance | 5 | 25% |

### Deployment Validation

The extended ensemble was evaluated across three
development splits using 1,524 validation windows.

| Verification | Result |
|---|---|
| Component prediction mismatches | 0 |
| Ensemble prediction mismatches | 0 |
| Maximum component probability difference | 0.0 |
| Official streaming interface | Passed |
| Copy and reset behavior | Passed |
| Inference order independence | Passed |
| Model state preservation | Passed |
| Extracted archive replay on Split 1 | Passed |

### Model Selection

The extended ensemble increased parameter count by 50%
while improving pooled validation performance by
0.44 percentage points.

The predefined advancement threshold was 0.50
percentage points.

The ten-model ensemble was retained as the default
candidate, limiting additional computational complexity.

### Validation Scope

All reported deployment checks were conducted locally.
These candidate packages were not uploaded during the
recorded checks. No official hidden-test score is claimed.

### Source Code and Results

- [Default ensemble builder](experiments/build_sinc_headnorm_v1.py)
- [Extended ensemble builder](experiments/build_sinc_logvar_blend_v1.py)
- [Candidate comparison](results/deployment_comparison.csv)
- [Default package validation](results/headnorm_deployment.json)
- [Extended package validation](results/deployment_validation.json)

Model weights and competition datasets are excluded.
Reproduction requires the original experiment artifacts,
training utilities and competition evaluation environment.
