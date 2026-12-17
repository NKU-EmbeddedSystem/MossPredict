# MossPredict

Official repository for **Data-Driven Prediction and Interpretation of Mössbauer Parameters in Molecular Iron Complexes**.

MossPredict provides molecular data loaders, descriptor extractors, machine-learning models, and tools for prediction and interpretation. Each experiment includes precomputed features, labels, a fixed set of input descriptors, and model hyperparameters.

## Contents

- [Pipeline Overview](#pipeline-overview)
- [Architecture & Directory Layout](#architecture--directory-layout)
- [Installation](#installation)
- [Typical Workflow](#typical-workflow)
- [Configuration System](#configuration-system)
- [Dataset Loaders and Classes](#dataset-loaders-and-classes)
- [Feature Extraction](#feature-extraction)
- [ML Model Types](#ml-model-types)
- [Feature Masks](#feature-masks)
- [Results and Interpretation](#results-and-interpretation)
- [Extending the Pipeline](#extending-the-pipeline)

## Pipeline Overview

```mermaid
flowchart TD
    data[Precomputed descriptors] --> mask[Apply the saved feature mask]
    mask --> fit[Train on the five predefined folds]
    params[Saved hyperparameters] --> fit
    fit --> scores[Out-of-fold predictions and metrics]
    fit --> models[Saved fold models and feature names]
    models --> predict[Predict external cases]
    external[External features in training order] --> predict
    models --> shap[SHAP analysis]
```

The diagram shows the default reproduction workflow. Optional hyperparameter tuning uses the same feature mask.

| Target | Property | Task |
|---|---|---|
| `IS` | Isomer shift | Regression |
| `QS` | Quadrupole splitting | Regression |
| `OS` | Fe oxidation state | Classification |
| `SPFE` | Fe spin state | Classification |
| `SP` | Molecular spin state | Classification |

IS and QS are expressed in mm/s. Spin labels use multiplicity, `2S+1`.

## Architecture & Directory Layout

| Path | Purpose |
|---|---|
| `moss_predict/__main__.py` | Command-line entry point |
| `moss_predict/data.py` | Precomputed-data loading and experiment definitions |
| `moss_predict/engine.py` | Training, baselines, and metric summaries |
| `moss_predict/external.py` | External-case prediction and evaluation |
| `moss_predict/analysis.py` | SHAP analysis and figures |
| `src/data/` | Dataset loaders and structure augmentation |
| `src/feature/` | Molecular, geometric, electronic, and spectroscopic descriptors |
| `src/feature/feature2D/` | Spherical projection descriptors |
| `src/task/` | Task definitions, feature assembly, caching, labels, and splits |
| `src/training/` | Tabular model training and hyperparameter tuning with optional data augmentation |
| `src/infer/` | Model fitting and evaluation with specified parameters |
| `src/infer/analysis/` | Feature importance and SHAP analysis |
| `src/utils/` | Configuration parsing, descriptor initialization, seeds, and plotting |
| `scripts/plot_shap_categories.py` | Feature-category contribution plots |
| `data/features/` | Precomputed inputs and experiment settings |
| `models/` | Locally generated model weights |
| `results/` | Predictions, metrics, and figures |

## Installation

Use Python 3.10 and run commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements cover the precomputed-feature workflow, SHAP, and plotting. Structure-based modules use user-supplied molecular and electronic-structure data with their chemistry dependencies. The optional XGBoost backend uses the `xgboost` package.

## Typical Workflow

### 1. Select an experiment

```bash
python -m moss_predict list
```

Experiment IDs combine a task prefix with `dft_without_mb`, `dft_with_mb`, `uma`, or `uma_aug`, for example `IS_dft_without_mb`.

### 2. Train models

Train all 20 experiments:

```bash
python -m moss_predict train --all --output models/run
```

Or train one experiment:

```bash
python -m moss_predict train \
  --experiment IS_dft_without_mb --output models/is_dft
```

Training uses the included numerical inputs, saved feature masks, model parameters, random seeds, and fold assignments. Weights are generated locally. Molecular spin models use separate odd and even subsets. A complete run produces 120 fold models.

Add `--resume` to skip completed experiments in the same run. Use `--jobs` to set the training job count.

### 3. View results

```bash
python -m moss_predict summarize \
  --runs models/run --output results/run/tables

python -m moss_predict figures \
  --runs models/run --output results/run/figures

python -m moss_predict baseline --output results/run
```

### 4. Predict external cases

```bash
python -m moss_predict external \
  --runs models/run --output results/run
```

This evaluates the 31 external UMA cases and the 16 SC-XRD cases. Predictions and metrics are saved under `results/run/external_refit/`.

## Configuration System

Each experiment is defined in `data/features/experiments/<experiment>/experiment.json`.

| Field | Meaning |
|---|---|
| `target` | IS, QS, OS, SPFE, or SP |
| `dataset` | Source dataset version, sample mode, and structure source |
| `model_type` | Model backend |
| `model_seed` | Training random seed |
| `best_params` | Model hyperparameters |
| `input_features` | Fixed input extractors and ordered feature names for each subset |
| `metric_aggregation` | Aggregation across subsets |

Subset directories contain `features.npz`, `feature_manifest.json`, `labels.json`, `samples.csv`, and `splits.json`. Augmented inputs also record parent-sample relationships and fold membership.

For structure-based workflows, `src/utils/main_helpers.py` provides `parse_yaml()`, including YAML `!include` support, and `init_feature_extractor()`. Descriptor definitions use a `type`, optional `params`, and a `use_cache` setting. `TaskData` manages extraction, caching, labels, and task splits.

## Dataset Loaders and Classes

All 20 experiments record `dataset.loader` as `v4` to identify the source dataset. Training reads the included feature matrices, labels, and folds through `PrecomputedTaskData`. External prediction reads the supplied feature matrices and saved models directly.

For workflows with raw V4 summaries and structures, `V4DataLoader` supports `all`, `single`, `multi`, `mol`, and `all_low` modes. Use `mol` for molecular spin prediction on pure-Fe compounds, optionally filtering by `sp_parity="odd"` or `"even"`. The `all_low` mode covers temperatures at or below 100 K.

### Core classes

| Class | Role |
|---|---|
| `BaseDataLoader` | Common dataset interface |
| `V4DataLoader` | Reads V4 summaries with DFT, UMA, or XTB structures |
| `BaseAugmentor`, `MetaFieldAugmentor` | Alternative structures with links to parent samples |
| `BaseFeatureExtractor` | Per-sample extraction, feature names, and postprocessing |
| `TaskData` | Features, labels, caches, augmentation, and cross-validation |
| `TargetType` | Prediction-target enumeration |
| `PrecomputedTaskData` | Task interface for the included feature matrices |

### Read precomputed inputs in Python

```python
from pathlib import Path
from moss_predict.data import experiment

settings, subsets = experiment(
    Path("data/features"), "IS_dft_without_mb"
)
task = subsets["all"]

X = task.selected_matrix()
y = task.arrays["y_encoded"]
feature_names = task.manifest["selected_feature_names"]

print(X.shape, y.shape, len(feature_names))
for train_indices, test_indices in task.split_folds.split():
    print(len(train_indices), len(test_indices))
```

The `task.features` mapping provides individual descriptor blocks and their names. `task.augmentor_features` and `task.augmentor_labels` provide the corresponding augmentation inputs.

## Feature Extraction

| Category | Modules or configuration types |
|---|---|
| Geometry and coordination | `geometry`, `coordination_cn`, `coordination_atoms`, `coordination_bond_length`, `coordination_shell_volume` |
| Distortion and symmetry | `distortion_cshm`, `distortion_rmsd`, their V2 variants, and `csm_c2/c4/c6/ci` |
| Electronic descriptors | Coordination electronegativity, charge statistics, dipoles, quadrupoles, and octupoles |
| Electrostatic potential | Surface ESP, extrema, coordination-shell ESP, and basin attractors |
| Molecular descriptors | `soap`, `soapv2`, `mpi`, and `complex_charge` |
| Spectroscopic descriptors | `mbparam`, `mbparam_is`, and `mbparam_qs` |
| State descriptors | `spin`, `spin_per_fe`, and `oxidation_state` |
| 2D projections | Charge, electronegativity, ESP extrema, and basin-attractor spherical maps |

Examples of extractor classes include `CoordinationNumberFeatureExtractor`, `CoordinationBondLengthStatsFeatureExtractor`, `GeometryFeatureExtractor`, `SOAPFeatureExtractor`, and `SOAPV2FeatureExtractor`.

Extractors follow the `BaseFeatureExtractor` interface: `_extract_single(data_idx)` computes a sample descriptor, `extract()` assembles the matrix, and `feature_names` identifies its columns. Optional postprocessing is controlled by `enable_post_process` and `_post_process()`.

## ML Model Types

| Backend | Classification | Regression |
|---|---|---|
| `rf` | Random forest | Random forest |
| `adaboost` | AdaBoost | AdaBoost |
| `xgboost` | XGBoost | XGBoost |
| `svm` / `svr` | Support vector classifier (`svm`) | Support vector regressor (`svr`) |
| `mlp` | scikit-learn MLPClassifier | scikit-learn MLPRegressor |
| `gb` | — | Gradient boosting |

`src/training/ml_trainer.py` implements model training and hyperparameter search. `ml_aug_trainer.py` handles augmentation-aware training. The corresponding `src/infer/ml_infer.py` and `ml_aug_infer.py` functions fit and evaluate models with specified hyperparameters.

By default, `train` uses the stored AdaBoost settings. Use `--retune` to search model hyperparameters on the same input features. Combine it with `--model-type` to evaluate another supported model.

## Feature Masks

For each subset, `train` reconstructs the mask from `selected_extractors` in `feature_manifest.json`. The data loader checks the resulting matrix against `X_selected` in `features.npz`. External prediction checks that the input feature names and their order match the saved model's `model_contract.json`.

The Python training functions also accept a supplied `feature_mask` in extractor order, or `feature_groups` together with a `feature_group_mask` in group order. For three entries, `[1, 0, 1]` enables the first and third. The helpers in `src/utils/infer_helpers.py` read saved parameters and group masks from existing result files.

## Results and Interpretation

| Output | Contents |
|---|---|
| `models/run/<experiment>/result.json` | Fold metrics, means, and standard deviations |
| `models/run/<experiment>/predictions.csv` | Out-of-fold targets and predictions |
| `models/run/<experiment>/<subset>/fold_*.joblib` | Trained models |
| `results/run/tables/paper_comparison.csv` | Metrics alongside the values reported in the paper |
| `results/run/figures/` | Regression plots and confusion matrices |
| `results/run/baselines_frozen/results.json` | Calibration baseline metrics |
| `results/run/external_refit/` | External predictions and evaluation summaries |

Regression metrics include MAE, RMSE, and R². Classification metrics include accuracy and macro-averaged F1, precision, and recall.

Calculate SHAP values for a trained model:

```bash
python -m moss_predict shap \
  --experiment IS_dft_without_mb --subset all \
  --runs models/run --output results/run/shap
```

Generate the feature-category plot from the included analysis inputs:

```bash
python scripts/plot_shap_categories.py --output-dir results/run/feature_categories
```

`src/infer/analysis/` provides feature-importance and SHAP routines.

## Extending the Pipeline

- Implement descriptors as subclasses of `BaseFeatureExtractor`, set their feature names, and register configuration types in `src/utils/main_helpers.py:init_feature_extractor()`.
- Add dataset formats through `BaseDataLoader` subclasses in `src/data/`.
- Add tabular models under `src/training/` and their fixed-parameter evaluation routines under `src/infer/`.

Run `python -m moss_predict --help` to view command options.
