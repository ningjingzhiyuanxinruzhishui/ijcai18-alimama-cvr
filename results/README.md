# Experiment Results

This directory contains lightweight experiment artifacts used to summarize the main results of the project.

```text
results/
├── baselines/
├── feature_engineering/
├── drift_diagnosis/
├── target_adaptation/
└── figures/
```

## Directory Structure

### `baselines/`

Results from `02-baselines.ipynb`, including compact model-comparison metrics and feature-importance summaries.

### `feature_engineering/`

Results from `03-feature-engineering.ipynb`, including cumulative feature-ablation metrics.

### `drift_diagnosis/`

Results from `04-drift-diagnosis.ipynb`, including compact diagnostics for:

- target-prior change;
- feature-space shift;
- adversarial validation;
- conditional adversarial validation;
- source-score calibration;
- PIT signal stability.

### `target_adaptation/`

Results from `05-target-adaptation.ipynb`, including target-domain ablation metrics, calibration diagnostics, and final temporal holdout results.

### `figures/`

Selected figures used in the project README and experiment interpretation.

## Repository Policy

Only lightweight and interpretable experiment artifacts are tracked in Git.

Large intermediate files are intentionally excluded, including:

```text
raw datasets
processed Parquet datasets
full prediction files
large serialized models
temporary caches
```

The notebooks contain the complete experimental workflow and the key displayed results.