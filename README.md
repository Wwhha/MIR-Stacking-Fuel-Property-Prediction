# MIR Spectroscopy & Stacking Ensemble Learning for Interpretable Fuel Blend Property Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/GUI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

Official code, deterministic hyperparameter optimization pipeline, aggregate benchmark tables, and locally deployable Streamlit graphical user interface (GUI) accompanying the manuscript:

> **Interpretable Fuel Blend Property Prediction Driven by MIR Spectroscopy and Stacking Ensemble Learning**  
> Leichao Wang, Tao Zheng, Tianli Hui, Rui Zhang, Haiyan Liu, Zhichang Liu, Chunming Xu, and Xianghai Meng*  
> *State Key Laboratory of Heavy Oil Processing, China University of Petroleum, Beijing 102249, P.R. China*  
> Submitted to *Fuel* (Manuscript ID: `JFUE-D-26-09777`)

---

## Overview

This repository provides a complete, reproducible workflow for predicting **density at 20 °C** and **pour point (PP)** of fatty acid methyl ester (FAME)–paraffinic hydrocarbon fuel blends from mid-infrared (ATR-FTIR) spectra:

1. **Canonical Spectral Preprocessing & Non-Overlapping Feature Extraction (`process_scripts/`, `process_main.py`)**
   - Second-order polynomial baseline correction → Savitzky–Golay smoothing (`window_length = 5`, `polyorder = 2`) → linear interpolation across the diamond-ATR / atmospheric CO₂ artifact region (`1800–2500 cm⁻¹`) → Standard Normal Variate (SNV) normalization and non-negative zero shifting.
   - Extraction of **50 chemically assigned MIR descriptors** (25 peak intensities + 25 half-prominence Simpson-integrated peak areas) using unique nearest-reference peak matching with non-overlapping half-gap tolerance caps (`min(15.0, 0.5 × min_neighbor_gap)`) and strict integration boundary clipping outside `1800–2500 cm⁻¹`.
2. **Strict Zero-Leakage 5 × 5 Nested Cross-Validation & Optuna TPE Tuning (`predictions_scripts/`)**
   - Evaluates 11 individual regressors (OLS Linear Regression baseline + 10 heterogeneous Level-1 base learners: `Ridge`, `Lasso`, `AdaBoost`, `LGBM`, `GPR`, `MLP`, `RFR`, `SVR`, `XGB`, `GBR`) and 5 candidate Level-2 meta-learners (`LR`, `Lasso`, `GPR`, `SVR`, `MLP`).
   - All scaling (`MinMaxScaler`), 300-trial multivariate/grouped TPE Optuna studies, and inner 5-fold out-of-fold (OOF) meta-feature generation are strictly isolated inside each outer training split.
3. **End-to-End SHAP Interpretability (`shap/`) & Generalization Diagnostics (`diagnostics/`)**
   - Computes exact end-to-end Shapley attributions across the full two-level stacking pipeline (`FullStackingPipeline`), residual coverage statistics (`±1σ`, `±2σ`, `MAPE`, `MedAE`, `MaxAE`, `±3 °C`), repeated-CV learning curves, base-learner residual correlation matrices, and Optuna convergence profiles.
4. **Locally Deployable Streamlit GUI (`gui_app/`) + Synthetic Demo (`demo_data/`)**
   - Interactive local web interface supporting file upload (`.xlsx`, `.csv`, `.txt`), manual paste, or built-in **purely synthetic demo spectra**, providing raw vs. preprocessed spectrum overlays, real-time dual-property inference, on-demand SHAP attribution charts, and CSV export.

---

## Manuscript Benchmark Summary (5 × 5 Nested CV)

| Target Property | Optimal Model | Pooled OOF $R^2$ | Pooled OOF RMSE | Pooled OOF MAE | Practical Tolerance / Error Summary |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Density (20 °C)** ($n = 139$) | **Stacking-GPR** | `0.9625` | `0.00580 g/cm³` | `0.00375 g/cm³` | `MAPE = 0.47%`; `97.1%` within `±0.01 g/cm³`; `98.6%` within `±2σ` |
| **Pour Point** ($n = 137$) | **Stacking-MLP** | `0.8825` | `3.28 °C` | `2.35 °C` | `MedAE = 1.61 °C`; `72.3%` within `±3 °C`; `83.9%` within `±4 °C`; `93.4%` within `±2σ` |

Complete aggregate metrics, search spaces, and optimal hyperparameters for all 11 individual models and 5 meta-learners are published under `results/`.

---

## Repository Structure

```text
.
├── .streamlit/
│   └── config.toml                        # Streamlit dark academic theme
├── process_main.py                        # CLI for spectral preprocessing, 50-D extraction & boundary audit
├── process_scripts/
│   ├── __init__.py
│   └── data_process.py                    # Canonical preprocessing & non-overlapping peak extraction
├── predictions_scripts/
│   ├── __init__.py
│   ├── run_nested_cv.py                   # Strict 5×5 nested CV + 300-trial Optuna TPE tuning CLI
│   ├── fun/
│   │   ├── __init__.py
│   │   └── train_fun.py                   # Deterministic local TPESampler & regression metrics
│   └── models/
│       ├── __init__.py
│       ├── base_model.py                  # All 11 individual models, 5 meta-learners & search spaces
│       └── stacking.py                    # Leak-free inner OOF generator & FullStackingPipeline
├── shap/
│   └── shap_blank.py                      # End-to-end stacking SHAP computation & summary tables
├── diagnostics/
│   └── run_r1_diagnostics.py              # Residual stats, learning curves, residual corr & convergence
├── sci_fig/
│   ├── generate_r1_figures.py             # Editable 150 mm publication SVG subfigure generator
│   └── compose_r1_figures.py              # Deterministic vector SVG multi-panel compositor
├── gui_app/
│   ├── app.py                             # Standalone local Streamlit GUI (with Synthetic Demo Mode)
│   ├── feature_extract.py                 # Canonical GUI preprocessing & 50-D extraction wrapper
│   ├── predict.py                         # Stacking inference & on-demand SHAP attribution module
│   ├── deploy_models.py                   # Exports user-trained stacking bundles to gui_app/models/
│   ├── requirements.txt                   # Minimal GUI dependencies
│   ├── run.sh                             # Portable local GUI launcher
│   └── models/                            # Pre-built SYNTHETIC DEMO weights (zero real sample data)
├── demo_data/
│   ├── README_DEMO.md                     # Explicit synthetic-data disclaimer
│   ├── generate_demo_spectra.py           # Purely analytic Gaussian/Lorentzian spectrum synthesizer
│   ├── build_demo_models.py               # Trains clearly tagged synthetic demo models for GUI verification
│   ├── run_demo_pipeline.py               # Headless end-to-end preprocessing + inference + SHAP smoke test
│   ├── synthetic_demo_spectra.csv         # 5 synthetic demo ATR-FTIR spectra (CSV)
│   └── synthetic_demo_spectra.xlsx        # 5 synthetic demo ATR-FTIR spectra (Excel)
├── results/                               # Strictly aggregate benchmark tables & optimal hyperparameters
│   ├── feature_definitions.csv            # 25 reference wavenumbers, half-gap tolerances & assignments
│   ├── model_specs/                       # Final architectures, search spaces & optimal hyperparameters
│   ├── nested_cv/{density,PP}/            # Aggregate fold/pooled metrics, Optuna params & convergence
│   ├── preprocessing/                     # Aggregate descriptor correlations & tolerance-fix comparison
│   ├── shap/                              # Aggregate mean(|SHAP|) rankings, area/intensity shares & overlaps
│   └── diagnostics/                       # Residual summary stats, learning curves, fold & boundary audits
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Fixed Random Seeds (Exact Reproducibility)

All stochastic components in the modeling, tuning, interpretability, and diagnostic pipelines use fixed deterministic seeds:

| Pipeline Component | Script / Function | Fixed Random Seed Specification |
| :--- | :--- | :--- |
| Outer 5-fold CV split (`KFold`, `shuffle=True`) | `predictions_scripts/run_nested_cv.py` | `42` |
| Level-1 inner 5-fold CV splits & OOF generation | `predictions_scripts/run_nested_cv.py` | `42 + outer_fold` (`final`: `42`) |
| Level-1 Optuna `TPESampler(multivariate=True, group=True)` | `predictions_scripts/run_nested_cv.py` | `1000 + outer_fold * 100 + model_idx` (`final`: `2000 + model_idx`) |
| Level-2 inner 5-fold CV splits | `predictions_scripts/run_nested_cv.py` | `142 + outer_fold` (`final`: `142`) |
| Level-2 Optuna `TPESampler(multivariate=True, group=True)` | `predictions_scripts/run_nested_cv.py` | `3000 + outer_fold * 100 + model_idx` (`final`: `4000 + model_idx`) |
| Outer-fold & final full-data estimator refitting | `predictions_scripts/models/base_model.py` | `42` |
| End-to-end SHAP `shap.Explainer` | `shap/shap_blank.py` | `42` |
| Repeated 5-fold CV learning curves (`3 × 5` `RepeatedKFold`) | `diagnostics/run_r1_diagnostics.py` | `42` (subsampling permutation: `10000 + split_id`) |
| Mutual information descriptor screening | `process_main.py` | `42` |

---

## Installation

Python 3.10–3.12 is recommended (tested on Python 3.11.13, `scikit-learn 1.6.1`, `optuna 4.3.0`, `lightgbm 4.6.0`, `xgboost 3.0.5`, `shap 0.50.0`, `streamlit 1.53.0`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quick Start: Run the Synthetic Demo & Local GUI

> **Note:** The repository ships with **purely synthetic demonstration spectra** (`demo_data/synthetic_demo_spectra.{csv,xlsx}`) and **synthetic demonstration weights** (`gui_app/models/`, tagged `"is_synthetic_demo": true`) so you can verify the complete pipeline immediately without requiring confidential industrial fuel data.

### 1. Headless End-to-End Smoke Test (Preprocessing → Inference → SHAP)

```bash
python demo_data/run_demo_pipeline.py
```

(To regenerate the synthetic spectra and synthetic demo weights from scratch at any time, run `python demo_data/build_demo_models.py`.)

### 2. Launch the Standalone Local Streamlit GUI

```bash
bash gui_app/run.sh
# or directly:
streamlit run gui_app/app.py
```

In the sidebar, select **Load Synthetic Demo** (or upload `demo_data/synthetic_demo_spectra.csv` / `.xlsx`), click **Analyze Spectra**, inspect the raw vs. preprocessed spectra and predicted density/pour point cards, expand **End-to-End SHAP Feature Attribution** to visualize local feature contributions, and export predictions or 50-D descriptors as CSV.

---

## Running Training, Evaluation & SHAP on Your Own Dataset

To train and evaluate the complete stacking framework on your own experimental ATR-FTIR dataset:

### Input File Schema (`data/spectra_with_targets.csv` or `.xlsx`)

- First row: column headers (`sample_id`, numeric wavenumber columns spanning `400–4000 cm⁻¹` parseable as floats, and target columns `density` [g/cm³] and/or `PP` [°C]).
- Subsequent rows: one sample spectrum and its corresponding measured properties per row.

### Step-by-Step Execution

```bash
# 1. Preprocess spectra, extract 50 non-overlapping MIR descriptors, and audit 1800-2500 cm-1 isolation
python process_main.py \
    --input data/spectra_with_targets.csv \
    --output-dir data/processed

# 2. Run strict zero-leakage 5x5 nested CV with 300 Optuna TPE trials per study
python predictions_scripts/run_nested_cv.py \
    --data data/processed/features_and_targets.csv \
    --masked-data data/processed/features_and_targets_masked.csv \
    --n-trials 300 \
    --max-workers 8 \
    --targets density PP

# 3. Compute end-to-end stacking SHAP attributions
python shap/shap_blank.py --data data/processed/features_and_targets.csv

# 4. Run residual, learning-curve, residual-diversity, and convergence diagnostics
python diagnostics/run_r1_diagnostics.py --data data/processed/features_and_targets.csv

# 5. Deploy your newly trained full-data stacking bundles into the local GUI
python gui_app/deploy_models.py

# 6. (Optional) Generate editable 150 mm vector SVG figures
python sci_fig/generate_r1_figures.py --data data/processed/features_and_targets.csv
python sci_fig/compose_r1_figures.py
```

---

## Data and Code Availability

All source code for ATR-FTIR preprocessing, non-overlapping 50-descriptor peak extraction, strict 5 × 5 nested cross-validation, deterministic 300-trial Optuna hyperparameter optimization with fixed random seeds, end-to-end SHAP interpretability, diagnostic analyses, and the locally deployable Streamlit GUI—together with aggregate cross-validation benchmark tables, optimal hyperparameter configurations, and purely synthetic demonstration spectra and demo weights—are openly released in this repository under the MIT License.

Because the industrial fuel blendstocks and formulated test matrices originate from a confidential industrial collaboration, the proprietary blend formulation schemes and volume ratios, raw and preprocessed experimental ATR-FTIR spectra, sample-level experimental fuel property records, sample-level out-of-fold prediction/SHAP matrices, and refitted non-parametric model weights (`GPR`/`SVR`) fitted on the confidential industrial samples are withheld from public redistribution under project confidentiality agreements. De-identified access to the restricted experimental data and refitted model weights may be considered by the corresponding author (`mengxh@cup.edu.cn`) upon reasonable academic request, subject to institutional and project approval.

---

## License

This project is released under the [MIT License](LICENSE).
