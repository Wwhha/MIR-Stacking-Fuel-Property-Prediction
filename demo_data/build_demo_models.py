"""Build purely synthetic demonstration models for the local Streamlit GUI.

IMPORTANT CONFIDENTIALITY NOTICE:
  Proprietary industrial fuel spectra, blend composition logs, sample-level
  property measurements, and trained non-parametric model weights (`GPR`/`SVR`)
  fitted on confidential industrial samples are withheld from this public
  repository.

  This script trains an identical two-level stacking architecture (MinMaxScaler
  -> 10 Level-1 base learners -> Stacking-GPR for Density & Stacking-MLP for
  Pour Point) EXCLUSIVELY on 60 purely mathematical synthetic spectra generated
  by `demo_data/generate_demo_spectra.py` and analytic synthetic target
  functions. The resulting artifacts are tagged `"is_synthetic_demo": true`
  so the GUI clearly displays a "Synthetic Demo Mode" banner.

Usage:
    python demo_data/build_demo_models.py
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_data.generate_demo_spectra import WAVENUMBER_GRID, generate_demo_files, synthesize_spectrum
from predictions_scripts.models.base_model import STACKING_BASE_MODELS, build_estimator
from predictions_scripts.models.stacking import generate_inner_oof_matrix
from process_scripts.data_process import (
    EXCLUDE_REGION_DEFAULT,
    REFERENCE_WAVENUMBERS,
    extract_reference_peak_features,
    preprocess_spectra,
)

warnings.filterwarnings("ignore")

GUI_MODELS_DIR = ROOT / "gui_app" / "models"
SPECS_DIR = ROOT / "results" / "nested_cv"


def _synthesize_training_corpus(n_samples: int = 60, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate purely synthetic 50-D features + analytic synthetic targets."""
    rng = np.random.default_rng(seed)
    fracs = rng.dirichlet([1.0, 1.0, 1.0], size=n_samples)
    raw_spectra = np.vstack([
        synthesize_spectrum(float(f[0]), float(f[1]), float(f[2]), rng)
        for f in fracs
    ])
    prep = preprocess_spectra(
        raw_spectra,
        WAVENUMBER_GRID,
        window_length=5,
        polyorder=2,
        baseline_degree=2,
        flatten_range=EXCLUDE_REGION_DEFAULT,
    )
    feat_df, _ = extract_reference_peak_features(
        prep,
        WAVENUMBER_GRID,
        ref_wavenumbers=REFERENCE_WAVENUMBERS,
        height=0.1,
        max_tolerance=15.0,
        exclude_region=EXCLUDE_REGION_DEFAULT,
    )
    X = feat_df.to_numpy(dtype=float)

    # Purely analytic synthetic target formulas (illustrative physical trends only)
    f_fame, f_lin, f_iso = fracs[:, 0], fracs[:, 1], fracs[:, 2]
    y_density = 0.758 + 0.105 * f_fame + 0.022 * f_lin - 0.004 * f_iso + rng.normal(0.0, 0.002, size=n_samples)
    y_pp = -36.0 + 36.0 * f_fame + 20.0 * f_lin - 6.0 * f_iso + rng.normal(0.0, 1.2, size=n_samples)
    return X, y_density, y_pp


def _load_published_params(target: str) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Dict[str, object]]]:
    p = SPECS_DIR / target / "final_models_best_params.json"
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["base"], data["meta"]


def _fit_and_save_demo_target(
    target: str,
    meta_name: str,
    X: np.ndarray,
    y: np.ndarray,
) -> None:
    base_params, meta_params = _load_published_params(target)

    base_scaler = MinMaxScaler()
    X_s = base_scaler.fit_transform(X)

    fitted_base: List[Tuple[str, object]] = []
    for mkey in STACKING_BASE_MODELS:
        est = build_estimator(mkey, base_params[mkey], seed=42, is_final=False)
        est.fit(X_s, y)
        fitted_base.append((mkey, est))

    oof_meta = generate_inner_oof_matrix(
        X, y, base_params_map=base_params, n_splits=5, seed=42, base_order=STACKING_BASE_MODELS, is_final=False
    )
    meta_scaler = MinMaxScaler()
    oof_meta_s = meta_scaler.fit_transform(oof_meta)
    meta_est = build_estimator(meta_name, meta_params[meta_name], seed=42, is_final=False)
    meta_est.fit(oof_meta_s, y)

    meta_pipe = Pipeline([
        ("meta_scaler", meta_scaler),
        ("meta_model", meta_est),
    ])

    GUI_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(GUI_MODELS_DIR / f"{target}_scaler.pkl", "wb") as f:
        pickle.dump(base_scaler, f)
    with open(GUI_MODELS_DIR / f"{target}_base_models.pkl", "wb") as f:
        pickle.dump(fitted_base, f)
    with open(GUI_MODELS_DIR / f"{target}_meta_model.pkl", "wb") as f:
        pickle.dump(meta_pipe, f)

    info = {
        "target": target,
        "is_synthetic_demo": True,
        "model_origin": (
            "SYNTHETIC_DEMO_ONLY: trained exclusively on 60 purely mathematical "
            "Gaussian/Lorentzian synthetic spectra for software verification; "
            "contains ZERO confidential industrial fuel data."
        ),
        "selected_meta_learner": meta_name,
        "base_model_order": list(STACKING_BASE_MODELS),
        "n_base_models": len(fitted_base),
        "n_features": int(X.shape[1]),
        "n_synthetic_samples": int(X.shape[0]),
        "meta_scaling": "MinMaxScaler wrapped inside meta_model Pipeline",
    }
    with open(GUI_MODELS_DIR / f"{target}_deploy_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"[DEMO MODEL] Built synthetic {target} pipeline (10 base + {meta_name}) -> {GUI_MODELS_DIR}")


def main() -> None:
    generate_demo_files()
    X, y_density, y_pp = _synthesize_training_corpus(n_samples=60, seed=42)
    _fit_and_save_demo_target("density", "GPR", X, y_density)
    _fit_and_save_demo_target("PP", "MLP", X, y_pp)

    # Save a small purely synthetic plain-text CSV background subset for fast GUI SHAP demo
    import pandas as pd
    from process_scripts.data_process import get_reference_feature_names

    bg_df = pd.DataFrame(X[:25], columns=get_reference_feature_names(REFERENCE_WAVENUMBERS))
    bg_df.insert(0, "sample_id", [f"SYNTHETIC_DEMO_BG_{i + 1:02d}" for i in range(len(bg_df))])
    bg_df.to_csv(GUI_MODELS_DIR / "demo_shap_background.csv", index=False)
    print(f"[DEMO DONE] Saved synthetic demo weights & SHAP background under {GUI_MODELS_DIR}")


if __name__ == "__main__":
    main()
