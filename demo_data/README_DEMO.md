# Synthetic Demonstration Data (`demo_data/`)

> **DISCLAIMER: SYNTHETIC DEMO SPECTRUM — NOT EXPERIMENTAL DATA**
>
> All spectral files (`synthetic_demo_spectra.csv`, `synthetic_demo_spectra.xlsx`)
> and default demo weights built by `build_demo_models.py` are **100% synthetic
> mathematical data** generated analytically as sums of pseudo-Voigt
> (Gaussian + Lorentzian) profiles near the 25 representative MIR wavenumbers.
> They do **not** contain, derive from, or reconstruct any proprietary industrial
> fuel blend composition, raw experimental ATR-FTIR spectrum, or experimental
> density / pour-point measurement from the manuscript.

## Files

- `generate_demo_spectra.py` — Purely analytic ATR-FTIR synthetic spectrum generator (2,523 wavenumbers from 3998.0 to 399.5 cm⁻¹).
- `synthetic_demo_spectra.csv` / `synthetic_demo_spectra.xlsx` — Five labeled synthetic demo spectra ready for direct upload into the Streamlit GUI.
- `build_demo_models.py` — Fits the exact 10-base-learner + Stacking-GPR (density) / Stacking-MLP (pour point) architecture using the published optimal hyperparameters on 60 purely synthetic spectra, writing `is_synthetic_demo: true` weights into `gui_app/models/`.
- `run_demo_pipeline.py` — Headless end-to-end verification script testing preprocessing, 50-D peak feature extraction, stacking inference, and SHAP attribution.

## Quick Verification

```bash
python demo_data/build_demo_models.py
python demo_data/run_demo_pipeline.py
```
