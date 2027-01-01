"""Headless end-to-end smoke test: preprocessing -> 50-D extraction -> stacking prediction -> SHAP.

Runs strictly inside this repository using `demo_data/synthetic_demo_spectra.csv`
and the synthetic demo weights under `gui_app/models/`, verifying complete
offline reproducibility without accessing any confidential or external files.

Usage:
    python demo_data/run_demo_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui_app.feature_extract import (
    extract_features_batch,
    parse_spectra_input,
    preprocess_spectra,
)
from gui_app.predict import Predictor


def main() -> None:
    demo_csv = ROOT / "demo_data" / "synthetic_demo_spectra.csv"
    if not demo_csv.exists():
        raise FileNotFoundError(f"Missing demo spectra CSV: {demo_csv}")

    df_raw = pd.read_csv(demo_csv, header=None)
    spectra, wavelengths, sample_ids = parse_spectra_input(df_raw.values)
    prep = preprocess_spectra(spectra, wavelengths)
    feats = extract_features_batch(prep, wavelengths)

    assert feats.shape == (len(sample_ids), 50), f"Unexpected feature shape: {feats.shape}"
    assert np.all(np.isfinite(feats)), "Non-finite values in extracted features"

    predictor = Predictor()
    assert predictor.load_models(), "Failed to load demo models"
    assert predictor.is_synthetic_demo, "Expected synthetic demo flag on public demo models"

    pred_df = predictor.predict_to_dataframe(feats, sample_ids)
    print("=== SYNTHETIC DEMO PREDICTIONS (NOT EXPERIMENTAL DATA) ===")
    print(pred_df.to_string(index=False))

    # End-to-end SHAP check on first synthetic demo spectrum
    shap_d = predictor.compute_shap_for_sample(feats[0], target="density", max_evals=120)
    shap_p = predictor.compute_shap_for_sample(feats[0], target="PP", max_evals=120)
    assert len(shap_d) == 50 and np.all(np.isfinite(shap_d["SHAP_Value"]))
    assert len(shap_p) == 50 and np.all(np.isfinite(shap_p["SHAP_Value"]))

    print("\n=== TOP-5 DEMO SHAP FEATURES (Sample 0, Density / Stacking-GPR) ===")
    print(shap_d.head(5).to_string(index=False))
    print("\n=== TOP-5 DEMO SHAP FEATURES (Sample 0, Pour Point / Stacking-MLP) ===")
    print(shap_p.head(5).to_string(index=False))
    print("\n[SMOKE TEST PASSED] Full end-to-end preprocessing, stacking inference, and SHAP succeeded.")


if __name__ == "__main__":
    main()
