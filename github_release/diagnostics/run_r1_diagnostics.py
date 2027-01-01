"""Numerical diagnostics for nested-CV residual distributions, learning curves,
base-learner residual diversity, outer-fold stability, and Optuna convergence.

Generates under `--output-dir` (default: `results/diagnostics/`):
  - r1_issue9_residual_statistics.{csv,json}
  - r3_issue20_learning_curves_{target}.csv
  - r3_issue20_base_residual_corr_{target}.csv
  - r3_issue20_fold_distribution.csv
  - r3_issue20_optuna_convergence_summary.csv

Usage:
    python diagnostics/run_r1_diagnostics.py --data data/processed/features_and_targets.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictions_scripts.models.base_model import STACKING_BASE_MODELS, build_estimator
from predictions_scripts.models.stacking import generate_inner_oof_matrix
from process_scripts.data_process import REFERENCE_WAVENUMBERS, get_reference_feature_names

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "features_and_targets.csv"
DEFAULT_NESTED_DIR = ROOT / "results" / "nested_cv"
DEFAULT_DIAG_DIR = ROOT / "results" / "diagnostics"

LC_FRACTIONS = [0.30, 0.50, 0.70, 0.85, 1.00]
LC_SINGLE_MODELS = ["LR", "Lasso", "RFR", "GBR", "XGB", "SVR", "GPR", "MLP"]


def _load_target(data_path: Path, target: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    df = pd.read_csv(data_path)
    canonical = get_reference_feature_names(REFERENCE_WAVENUMBERS)
    feat_cols = canonical if all(c in df.columns for c in canonical) else list(df.columns[1:-7])
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if target == "PP":
        df = df[~df["PP"].isin([-67, -60])].reset_index(drop=True)
    return df[feat_cols].to_numpy(dtype=float), df[target].to_numpy(dtype=float), feat_cols


def _compute_residual_statistics(nested_dir: Path, diag_dir: Path, targets: List[str]) -> None:
    rows: List[Dict[str, object]] = []
    details: Dict[str, object] = {}

    for target in targets:
        oof_path = nested_dir / target / "meta_outer_oof_predictions.csv"
        if not oof_path.exists():
            print(f"[Diagnostics] Skipping residual stats for {target} (missing {oof_path}).")
            continue
        oof_df = pd.read_csv(oof_path)
        details[target] = {}
        for meta in ["MLP", "SVR", "GPR", "Lasso", "LR"]:
            sub = oof_df[oof_df["model"] == meta]
            y_true = sub["y_true"].to_numpy(dtype=float)
            y_pred = sub["y_pred"].to_numpy(dtype=float)
            res = y_true - y_pred
            abs_res = np.abs(res)
            mu = float(np.mean(res))
            sigma = float(np.std(res, ddof=1))

            pct_1s_zero = float(np.mean(abs_res <= sigma) * 100.0)
            pct_2s_zero = float(np.mean(abs_res <= 2.0 * sigma) * 100.0)
            pct_1s_mean = float(np.mean(np.abs(res - mu) <= sigma) * 100.0)
            pct_2s_mean = float(np.mean(np.abs(res - mu) <= 2.0 * sigma) * 100.0)

            nonzero = y_true != 0
            n_zero = int((~nonzero).sum())
            mape_nonzero = float(np.mean(np.abs(res[nonzero] / y_true[nonzero])) * 100.0)

            row: Dict[str, object] = {
                "target": target,
                "meta_learner": meta,
                "n_samples": int(len(y_true)),
                "rmse": float(root_mean_squared_error(y_true, y_pred)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "medae": float(median_absolute_error(y_true, y_pred)),
                "r2": float(r2_score(y_true, y_pred)),
                "max_abs_residual": float(np.max(abs_res)),
                "mean_residual": mu,
                "std_residual_sigma": sigma,
                "pct_within_1sigma_about_0": pct_1s_zero,
                "pct_within_2sigma_about_0": pct_2s_zero,
                "pct_within_1sigma_about_mean": pct_1s_mean,
                "pct_within_2sigma_about_mean": pct_2s_mean,
                "n_zero_true": n_zero,
                "mape_pct_all_or_nonzero": mape_nonzero,
                "mape_note": (
                    "Exact MAPE over all samples"
                    if n_zero == 0
                    else f"Excludes {n_zero} sample(s) with y_true == 0 C; use MAE/MedAE as primary for PP"
                ),
            }
            if target == "density":
                row["pct_within_0.01_g_cm3"] = float(np.mean(abs_res <= 0.01) * 100.0)
                row["pct_within_0.005_g_cm3"] = float(np.mean(abs_res <= 0.005) * 100.0)
            else:
                row["pct_within_3C"] = float(np.mean(abs_res <= 3.0) * 100.0)
                row["pct_within_4C"] = float(np.mean(abs_res <= 4.0) * 100.0)
                row["pct_within_6C"] = float(np.mean(abs_res <= 6.0) * 100.0)

            rows.append(row)
            details[target][meta] = row

    if rows:
        pd.DataFrame(rows).to_csv(diag_dir / "r1_issue9_residual_statistics.csv", index=False)
        with open(diag_dir / "r1_issue9_residual_statistics.json", "w", encoding="utf-8") as f:
            json.dump(details, f, indent=2, ensure_ascii=False)
        print("[Diagnostics] Saved residual distribution statistics.", flush=True)


def _lc_split_worker(task: Tuple) -> List[Dict[str, object]]:
    target, split_id, tr_idx, va_idx, X, y, base_params, meta_params = task
    rng = np.random.default_rng(10000 + split_id)
    tr_perm = rng.permutation(tr_idx)
    y_va = y[va_idx]
    out: List[Dict[str, object]] = []

    for frac in LC_FRACTIONS:
        n_sub = max(25, int(round(len(tr_perm) * frac)))
        sub_idx = tr_perm[:n_sub]
        X_sub, y_sub = X[sub_idx], y[sub_idx]
        scaler = MinMaxScaler()
        X_sub_s = scaler.fit_transform(X_sub)
        X_va_s = scaler.transform(X[va_idx])

        for mkey in LC_SINGLE_MODELS:
            params = {} if mkey == "LR" else base_params[mkey]
            est = build_estimator(mkey, params, seed=42, is_final=False)
            est.fit(X_sub_s, y_sub)
            p_tr = est.predict(X_sub_s)
            p_va = est.predict(X_va_s)
            out.append({
                "target": target,
                "split_id": split_id,
                "train_fraction": frac,
                "n_train": n_sub,
                "model": mkey,
                "train_rmse": float(root_mean_squared_error(y_sub, p_tr)),
                "val_rmse": float(root_mean_squared_error(y_va, p_va)),
                "train_r2": float(r2_score(y_sub, p_tr)),
                "val_r2": float(r2_score(y_va, p_va)),
            })

        meta_tr = generate_inner_oof_matrix(
            X_sub, y_sub, base_params, n_splits=5, seed=42, is_final=False
        )
        meta_va_cols = []
        for mkey in STACKING_BASE_MODELS:
            est = build_estimator(mkey, base_params[mkey], seed=42, is_final=False)
            est.fit(X_sub_s, y_sub)
            meta_va_cols.append(est.predict(X_va_s))
        meta_va = np.column_stack(meta_va_cols)

        ms = MinMaxScaler()
        meta_tr_s = ms.fit_transform(meta_tr)
        meta_va_s = ms.transform(meta_va)
        for m_name in ["GPR", "MLP", "SVR"]:
            m_est = build_estimator(m_name, meta_params[m_name], seed=42, is_final=False)
            m_est.fit(meta_tr_s, y_sub)
            p_tr = m_est.predict(meta_tr_s)
            p_va = m_est.predict(meta_va_s)
            out.append({
                "target": target,
                "split_id": split_id,
                "train_fraction": frac,
                "n_train": n_sub,
                "model": f"Stacking-{m_name}",
                "train_rmse": float(root_mean_squared_error(y_sub, p_tr)),
                "val_rmse": float(root_mean_squared_error(y_va, p_va)),
                "train_r2": float(r2_score(y_sub, p_tr)),
                "val_r2": float(r2_score(y_va, p_va)),
            })

    return out


def _compute_generalization_diagnostics(
    data_path: Path, nested_dir: Path, diag_dir: Path, targets: List[str], max_workers: int
) -> None:
    # 1. Outer 5-fold target distribution stats
    if data_path.exists():
        dist_rows = []
        for target in targets:
            _, y, _ = _load_target(data_path, target)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            for f_idx, (_, te_idx) in enumerate(kf.split(y)):
                yf = y[te_idx]
                dist_rows.append({
                    "target": target,
                    "outer_fold": f_idx,
                    "n": int(len(yf)),
                    "mean": float(np.mean(yf)),
                    "std": float(np.std(yf, ddof=1)),
                    "min": float(np.min(yf)),
                    "median": float(np.median(yf)),
                    "max": float(np.max(yf)),
                    "skewness": float(skew(yf)),
                })
        pd.DataFrame(dist_rows).to_csv(diag_dir / "r3_issue20_fold_distribution.csv", index=False)

    # 2. Base-model outer OOF residual correlation matrices (10x10)
    for target in targets:
        oof_p = nested_dir / target / "base_outer_oof_predictions.csv"
        if oof_p.exists():
            oof_df = pd.read_csv(oof_p)
            piv = oof_df[oof_df["model"].isin(STACKING_BASE_MODELS)].pivot(
                index="sample_idx", columns="model", values="residual"
            )[STACKING_BASE_MODELS]
            piv.corr().to_csv(diag_dir / f"r3_issue20_base_residual_corr_{target}.csv")

    # 3. Optuna convergence milestones (10, 25, 50, 100, 150, 200, 300)
    milestones = [10, 25, 50, 100, 150, 200, 300]
    conv_rows = []
    for target in targets:
        conv_p = nested_dir / target / "optuna_convergence_history.csv"
        if not conv_p.exists():
            continue
        cdf = pd.read_csv(conv_p)
        for (stage, model), grp in cdf.groupby(["stage", "model"]):
            grp = grp.sort_values("trial")
            rec: Dict[str, object] = {"target": target, "stage": stage, "model": model}
            final_best = float(grp["best_so_far_rmse"].iloc[-1])
            for m in milestones:
                sub = grp[grp["trial"] < m]
                rec[f"best_at_{m}"] = float(sub["best_so_far_rmse"].iloc[-1]) if len(sub) > 0 else np.nan
            within_1pct = grp[grp["best_so_far_rmse"] <= final_best * 1.01]
            rec["trial_within_1pct_of_final"] = int(within_1pct["trial"].iloc[0] + 1) if len(within_1pct) else np.nan
            conv_rows.append(rec)
    if conv_rows:
        pd.DataFrame(conv_rows).to_csv(diag_dir / "r3_issue20_optuna_convergence_summary.csv", index=False)

    # 4. Repeated 5-fold CV learning curves (3 repeats x 5 folds = 15 splits per target)
    if not data_path.exists():
        return
    tasks = []
    for target in targets:
        params_path = nested_dir / target / "final_models_best_params.json"
        if not params_path.exists():
            continue
        X, y, _ = _load_target(data_path, target)
        with open(params_path, encoding="utf-8") as f:
            best_p = json.load(f)
        rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
        for s_id, (tr_idx, va_idx) in enumerate(rkf.split(X)):
            tasks.append((target, s_id, tr_idx, va_idx, X, y, best_p["base"], best_p["meta"]))

    if tasks:
        print(f"[Diagnostics] Running {len(tasks)} learning-curve splits...", flush=True)
        all_lc_rows: List[Dict[str, object]] = []
        with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            for res_rows in ex.map(_lc_split_worker, tasks):
                all_lc_rows.extend(res_rows)

        lc_df = pd.DataFrame(all_lc_rows)
        for target in targets:
            sub = lc_df[lc_df["target"] == target]
            if len(sub) == 0:
                continue
            agg = (
                sub.groupby(["model", "train_fraction"], as_index=False)
                .agg(
                    n_train_mean=("n_train", "mean"),
                    train_rmse_mean=("train_rmse", "mean"),
                    train_rmse_std=("train_rmse", "std"),
                    val_rmse_mean=("val_rmse", "mean"),
                    val_rmse_std=("val_rmse", "std"),
                    train_r2_mean=("train_r2", "mean"),
                    train_r2_std=("train_r2", "std"),
                    val_r2_mean=("val_r2", "mean"),
                    val_r2_std=("val_r2", "std"),
                )
            )
            agg.to_csv(diag_dir / f"r3_issue20_learning_curves_{target}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nested-CV diagnostic analyses")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--nested-dir", type=Path, default=DEFAULT_NESTED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIAG_DIR)
    parser.add_argument("--targets", nargs="+", default=["density", "PP"])
    parser.add_argument("--max-workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _compute_residual_statistics(args.nested_dir, args.output_dir, args.targets)
    _compute_generalization_diagnostics(args.data, args.nested_dir, args.output_dir, args.targets, args.max_workers)
    print("[Diagnostics DONE]", flush=True)


if __name__ == "__main__":
    main()
