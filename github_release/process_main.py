"""Reproducible ATR-FTIR spectral preprocessing, 50-descriptor extraction,
and 1800-2500 cm-1 boundary-isolation audit CLI.

Usage on user-supplied spectra + target table (CSV or Excel):
    python process_main.py --input data/spectra_with_targets.csv --output-dir data/processed

Usage in feature-extraction-only mode (e.g., on the synthetic demo spectra):
    python process_main.py --input demo_data/synthetic_demo_spectra.csv --features-only --output-dir demo_data/out

Expected input table schema:
  - Column 0: `sample_id` (optional if all columns are numeric wavenumbers)
  - Numeric wavenumber columns: headers parseable as float within [350, 4500] cm-1
  - Optional target columns (when `--features-only` is not set):
    `density` (g/cm3 at 20 C) and/or `PP` (pour point in C).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression

from process_scripts.data_process import (
    EXCLUDE_REGION_DEFAULT,
    REFERENCE_WAVENUMBERS,
    compute_effective_tolerances,
    extract_reference_peak_features,
    get_reference_feature_names,
    preprocess_spectra,
    preprocess_spectra_masked,
)

ROOT = Path(__file__).resolve().parent


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    """Strip censoring symbols such as '<' before parsing to float."""
    cleaned = (
        s.astype(str)
        .str.strip()
        .str.replace("<", "", regex=False)
        .str.replace("\uff1c", "", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _detect_columns(df: pd.DataFrame) -> Tuple[Optional[str], List[str], np.ndarray, List[str]]:
    """Separate sample ID column, numeric wavenumber columns, and target columns."""
    wn_cols: List[str] = []
    wn_vals: List[float] = []
    other_cols: List[str] = []

    for col in df.columns:
        try:
            val = float(str(col).strip())
            if 350.0 <= val <= 4500.0:
                wn_cols.append(str(col))
                wn_vals.append(val)
                continue
        except ValueError:
            pass
        other_cols.append(str(col))

    if len(wn_cols) < 10:
        raise ValueError(
            "Could not identify wavenumber header columns in [350, 4500] cm-1. "
            "Ensure the first row contains numeric wavenumbers."
        )

    sample_col: Optional[str] = None
    target_cols: List[str] = []
    for c in other_cols:
        if sample_col is None and c.lower() in {"sample_id", "sample", "id", "name", "unnamed: 0"}:
            sample_col = c
        else:
            target_cols.append(c)

    return sample_col, wn_cols, np.asarray(wn_vals, dtype=float), target_cols


def _compute_correlations(
    df_feat: pd.DataFrame,
    y_density: Optional[np.ndarray],
    y_pp: Optional[np.ndarray],
    pp_mask: Optional[np.ndarray],
) -> pd.DataFrame:
    """Compute Pearson r, Spearman rho, and Mutual Information for all 50 features."""
    rows: List[Dict[str, object]] = []
    X_all = df_feat.to_numpy(dtype=float)

    mi_d = mutual_info_regression(X_all, y_density, random_state=42) if y_density is not None else None
    if y_pp is not None and pp_mask is not None:
        X_p = df_feat.loc[pp_mask].to_numpy(dtype=float)
        mi_p = mutual_info_regression(X_p, y_pp, random_state=42)
    else:
        X_p, mi_p = None, None

    for j, col in enumerate(df_feat.columns):
        rec: Dict[str, object] = {
            "feature": col,
            "descriptor_type": "area" if "Area" in col else "intensity",
            "nonzero_count": int((X_all[:, j] != 0).sum()),
            "mean": float(np.mean(X_all[:, j])),
            "std": float(np.std(X_all[:, j])),
        }
        if y_density is not None and mi_d is not None:
            xd = X_all[:, j]
            if np.std(xd) == 0:
                pr_d, pp_d, sr_d, sp_d = 0.0, 1.0, 0.0, 1.0
            else:
                pr_d, pp_d = pearsonr(xd, y_density)
                sr_d, sp_d = spearmanr(xd, y_density)
            rec.update({
                "density_pearson_r": float(pr_d),
                "density_pearson_p": float(pp_d),
                "density_spearman_rho": float(sr_d),
                "density_spearman_p": float(sp_d),
                "density_mi": float(mi_d[j]),
            })
        if y_pp is not None and X_p is not None and mi_p is not None:
            xp = X_p[:, j]
            if np.std(xp) == 0:
                pr_p, pp_p, sr_p, sp_p = 0.0, 1.0, 0.0, 1.0
            else:
                pr_p, pp_p = pearsonr(xp, y_pp)
                sr_p, sp_p = spearmanr(xp, y_pp)
            rec.update({
                "pp_pearson_r": float(pr_p),
                "pp_pearson_p": float(pp_p),
                "pp_spearman_rho": float(sr_p),
                "pp_spearman_p": float(sp_p),
                "pp_mi": float(mi_p[j]),
            })
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MIR spectral preprocessing, 50-descriptor extraction, and boundary audit."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "spectra_with_targets.csv",
        help="Path to input CSV or Excel (.xlsx) file containing raw ATR-FTIR spectra.",
    )
    parser.add_argument(
        "--sheet",
        type=str,
        default=None,
        help="Optional Excel sheet name when --input is an .xlsx workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="Directory where extracted features and audit summaries will be written.",
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help="Extract 50 spectral features without requiring target columns.",
    )
    parser.add_argument(
        "--exclude-pp-values",
        type=float,
        nargs="*",
        default=[-67.0, -60.0],
        help="Censored pour-point values excluded from PP correlation summaries.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input spectral file not found: {args.input}\n"
            "Provide your own ATR-FTIR CSV/XLSX via --input, or run on the synthetic demo:\n"
            "  python process_main.py --input demo_data/synthetic_demo_spectra.csv "
            "--features-only --output-dir demo_data/out"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.input.suffix.lower() in {".xlsx", ".xls"}:
        df_raw = pd.read_excel(args.input, sheet_name=args.sheet or 0, header=0)
    else:
        df_raw = pd.read_csv(args.input, header=0)
    df_raw.columns = df_raw.columns.astype(str)

    sample_col, wn_cols, wavelengths, target_cols = _detect_columns(df_raw)
    sample_ids = (
        df_raw[sample_col].astype(str).tolist()
        if sample_col is not None
        else [f"Sample_{i + 1:03d}" for i in range(len(df_raw))]
    )
    raw_spectra = df_raw[wn_cols].to_numpy(dtype=float)

    print(
        f"[Step 1] Loaded {raw_spectra.shape[0]} spectra x {raw_spectra.shape[1]} wavenumbers "
        f"({wavelengths.min():.2f} to {wavelengths.max():.2f} cm-1)",
        flush=True,
    )

    # 1. Canonical preprocessing
    prep = preprocess_spectra(
        raw_spectra,
        wavelengths,
        window_length=5,
        polyorder=2,
        baseline_degree=2,
        flatten_range=EXCLUDE_REGION_DEFAULT,
    )

    # 2. Masked preprocessing sensitivity check (excluding [1800, 2500] cm-1 prior to SNV)
    prep_masked, wl_kept = preprocess_spectra_masked(
        raw_spectra,
        wavelengths,
        window_length=5,
        polyorder=2,
        baseline_degree=2,
        exclude_region=EXCLUDE_REGION_DEFAULT,
    )
    keep_mask = ~((wavelengths >= EXCLUDE_REGION_DEFAULT[0]) & (wavelengths <= EXCLUDE_REGION_DEFAULT[1]))
    snv_corrs = [
        float(np.corrcoef(prep[i, keep_mask], prep_masked[i])[0, 1])
        for i in range(raw_spectra.shape[0])
    ]

    # 3. Extract 50 non-overlapping MIR descriptors (canonical + masked sensitivity)
    feat_df, audit_df = extract_reference_peak_features(
        prep,
        wavelengths,
        ref_wavenumbers=REFERENCE_WAVENUMBERS,
        height=0.1,
        max_tolerance=15.0,
        exclude_region=EXCLUDE_REGION_DEFAULT,
        sample_ids=sample_ids,
    )
    feat_masked_df, _ = extract_reference_peak_features(
        prep_masked,
        wl_kept,
        ref_wavenumbers=REFERENCE_WAVENUMBERS,
        height=0.1,
        max_tolerance=15.0,
        exclude_region=EXCLUDE_REGION_DEFAULT,
        sample_ids=sample_ids,
    )

    # 4. Assemble output feature table (+ optional target columns)
    out_parts = [pd.DataFrame({"sample_id": sample_ids}), feat_df]
    out_masked_parts = [pd.DataFrame({"sample_id": sample_ids}), feat_masked_df]
    y_density: Optional[np.ndarray] = None
    y_pp: Optional[np.ndarray] = None
    pp_mask: Optional[np.ndarray] = None

    if not args.features_only and target_cols:
        tdf = pd.DataFrame(index=df_raw.index)
        for col in target_cols:
            tdf[col] = _clean_numeric_series(df_raw[col])
        out_parts.append(tdf.reset_index(drop=True))
        out_masked_parts.append(tdf.reset_index(drop=True))
        if "density" in tdf.columns and not tdf["density"].isna().any():
            y_density = tdf["density"].to_numpy(dtype=float)
        if "PP" in tdf.columns:
            pp_s = tdf["PP"]
            pp_mask = (~pp_s.isna() & ~pp_s.isin(args.exclude_pp_values)).to_numpy()
            if pp_mask.sum() > 2:
                y_pp = pp_s.loc[pp_mask].to_numpy(dtype=float)

    dataset_df = pd.concat(out_parts, axis=1)
    dataset_masked_df = pd.concat(out_masked_parts, axis=1)
    dataset_df.to_csv(args.output_dir / "features_and_targets.csv", index=False)
    dataset_masked_df.to_csv(args.output_dir / "features_and_targets_masked.csv", index=False)

    if y_density is not None or y_pp is not None:
        corr_df = _compute_correlations(feat_df, y_density, y_pp, pp_mask)
        corr_df.to_csv(args.output_dir / "feature_target_correlations.csv", index=False)

    # 5. Aggregate boundary-isolation audit across the 25 reference bands
    eff_tols = compute_effective_tolerances(REFERENCE_WAVENUMBERS, max_tolerance=15.0)
    summary_rows: List[Dict[str, object]] = []
    for k, ref_w in enumerate(REFERENCE_WAVENUMBERS):
        sub = audit_df[audit_df["ref_wavenumber"] == ref_w] if len(audit_df) else pd.DataFrame()
        if len(sub) == 0:
            summary_rows.append({
                "ref_wavenumber": ref_w,
                "eff_tolerance_cm-1": float(eff_tols[k]),
                "matched_samples": 0,
                "raw_overlap_count": 0,
                "clipped_count": 0,
                "clipped_overlap_count": 0,
            })
        else:
            summary_rows.append({
                "ref_wavenumber": ref_w,
                "eff_tolerance_cm-1": float(eff_tols[k]),
                "matched_samples": int(len(sub)),
                "matched_wn_min": float(sub["matched_wavenumber"].min()),
                "matched_wn_max": float(sub["matched_wavenumber"].max()),
                "raw_bound_lo_min": float(sub["raw_bound_lo"].min()),
                "raw_bound_hi_max": float(sub["raw_bound_hi"].max()),
                "raw_overlap_count": int(sub["raw_overlaps_exclude"].sum()),
                "clipped_bound_lo_min": float(sub["clipped_bound_lo"].min()),
                "clipped_bound_hi_max": float(sub["clipped_bound_hi"].max()),
                "clipped_count": int(sub["was_clipped"].sum()),
                "clipped_overlap_count": int(sub["clipped_overlaps_exclude"].sum()),
            })
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "boundary_audit_summary.csv", index=False)

    validation = {
        "n_samples": int(raw_spectra.shape[0]),
        "n_wavenumbers": int(raw_spectra.shape[1]),
        "n_features": len(get_reference_feature_names(REFERENCE_WAVENUMBERS)),
        "exclude_region_cm-1": list(EXCLUDE_REGION_DEFAULT),
        "total_peaks_matched": int(len(audit_df)),
        "raw_integration_bounds_crossing_exclude": int(audit_df["raw_overlaps_exclude"].sum()) if len(audit_df) else 0,
        "clipped_integration_bounds_crossing_exclude": int(audit_df["clipped_overlaps_exclude"].sum()) if len(audit_df) else 0,
        "snv_flatten_vs_masked_corr_min": float(min(snv_corrs)),
        "snv_flatten_vs_masked_corr_mean": float(np.mean(snv_corrs)),
    }
    with open(args.output_dir / "preprocessing_validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)

    print(
        f"[DONE] Saved 50-descriptor table ({dataset_df.shape}) and boundary audit to {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
