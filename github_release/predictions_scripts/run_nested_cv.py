"""Strict zero-leakage 5x5 Nested CV + final full-data Optuna TPE tuning.

Pipeline:
  1. Level-1 parallel Optuna tuning (300 trials each, deterministic local TPE):
       2 targets x (5 outer folds + 1 final full-data run) x 10 base models = 120 studies
  2. Outer evaluation of all 11 single models (LR baseline + 10 tuned base learners)
     AND leak-free inner 5-fold OOF meta-feature generation inside each outer fold
     (plus full-data 5-fold OOF for final meta-learner selection)
  3. Level-2 parallel Optuna tuning (300 trials each):
       2 targets x (5 outer folds + 1 final full-data run) x 4 tunable meta models = 48 studies
  4. Outer evaluation of all 5 candidate meta-learners (LR, Lasso, GPR, SVR, MLP)
     + refitting of the unique final deployed stacking bundle
  5. Export of architecture/hyperparameter specs and optional [1800, 2500] cm-1
     masked-SNV sensitivity check (if `--masked-data` is provided).

Fixed random seeds (identical to manuscript protocol):
  - Outer 5-fold KFold split:                 random_state = 42
  - Level-1 inner 5-fold KFold split:         seed = 42 + outer_fold (final: 42)
  - Level-1 Optuna TPE sampler & estimator:   seed = 1000 + outer_fold * 100 + model_idx
                                              (final: 2000 + model_idx)
  - Level-2 inner 5-fold KFold split:         seed = 142 + outer_fold (final: 142)
  - Level-2 Optuna TPE sampler & estimator:   seed = 3000 + outer_fold * 100 + model_idx
                                              (final: 4000 + model_idx)
  - Outer & final refit estimators:           seed = 42

Usage:
    python predictions_scripts/run_nested_cv.py \\
        --data data/processed/features_and_targets.csv \\
        --n-trials 300 --max-workers 8 --targets density PP
"""

from __future__ import annotations

import os

# Pin BLAS/OpenMP threads BEFORE importing numpy/scipy/sklearn/lightgbm/xgboost
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictions_scripts.fun.train_fun import calculate_metrics, optimize_model_local
from predictions_scripts.models.base_model import (
    ALL_SINGLE_MODELS,
    META_MODELS,
    STACKING_BASE_MODELS,
    build_estimator,
    describe_model_architecture,
    make_objective,
)
from predictions_scripts.models.stacking import (
    FullStackingPipeline,
    generate_inner_oof_matrix,
    make_scaled_folds,
)
from process_scripts.data_process import REFERENCE_WAVENUMBERS, get_reference_feature_names

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "features_and_targets.csv"
DEFAULT_RESULTS_DIR = ROOT / "results"
TUNABLE_META_MODELS = ["Lasso", "GPR", "SVR", "MLP"]


def _fmt_sec(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def _log(msg: str, progress_log: Path) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(progress_log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _update_progress_json(
    progress_json: Path, stage: str, done: int, total: int, elapsed: float, last_item: str
) -> None:
    pct = (done / total * 100.0) if total > 0 else 100.0
    eta = ((elapsed / done) * (total - done)) if done > 0 else None
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "done": int(done),
        "total": int(total),
        "percent": round(pct, 1),
        "elapsed_sec": round(elapsed, 1),
        "elapsed_str": _fmt_sec(elapsed),
        "eta_str": _fmt_sec(eta) if eta is not None else "estimating...",
        "last_item": last_item,
    }
    with open(progress_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _load_target_dataset(
    path: Path, target: str, exclude_pp_values: Tuple[float, ...] = (-67.0, -60.0)
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    df = pd.read_csv(path)
    canonical_feats = get_reference_feature_names(REFERENCE_WAVENUMBERS)
    if all(c in df.columns for c in canonical_feats):
        feat_cols = canonical_feats
    else:
        feat_cols = [c for c in df.columns if c not in {"sample_id", "density", "PP", "Heat", "CFPP", "Viscosity", "FP", "Acid"}]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {path}")

    df = df.dropna(subset=[target]).reset_index(drop=True)
    if target == "PP" and exclude_pp_values:
        df = df[~df["PP"].isin(list(exclude_pp_values))].reset_index(drop=True)

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    if "sample_id" in df.columns:
        sample_ids = df["sample_id"].astype(str).tolist()
    else:
        sample_ids = [f"Sample_{i + 1:03d}" for i in range(len(df))]
    return X, y, feat_cols, sample_ids


def _tune_worker(task: Tuple) -> Tuple[str, str, str, Dict[str, object], float, Dict, Dict, List[Dict[str, object]], float]:
    """Worker executed in ProcessPoolExecutor for a single Optuna study."""
    target, run_id, model_key, folds_data, n_trials, seed, record_history = task
    t0 = time.time()
    obj = make_objective(model_key, folds_data, seed=seed)
    study_name = f"{target}_{run_id}_{model_key}"
    best_params, best_trial, history = optimize_model_local(
        study_name=study_name,
        objective_func=obj,
        n_trials=n_trials,
        seed=seed,
        record_history=record_history,
    )
    dt = time.time() - t0
    train_m = dict(best_trial.user_attrs.get("train_metrics", {}))
    test_m = dict(best_trial.user_attrs.get("test_metrics", {}))
    return target, run_id, model_key, best_params, float(best_trial.value), train_m, test_m, history, dt


def _oof_worker(task: Tuple) -> Tuple[str, str, np.ndarray]:
    """Worker to compute inner OOF meta-feature matrix for one (target, run_id)."""
    target, run_id, X_sub, y_sub, base_params_map, inner_seed = task
    oof = generate_inner_oof_matrix(
        X_sub,
        y_sub,
        base_params_map=base_params_map,
        n_splits=5,
        seed=inner_seed,
        base_order=STACKING_BASE_MODELS,
        is_final=True,
    )
    return target, run_id, oof


def _summarize_metrics(fold_df: pd.DataFrame, oof_df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        sub = fold_df[fold_df["model"] == m]
        oof_sub = oof_df[oof_df["model"] == m]
        pooled = calculate_metrics(oof_sub["y_true"].to_numpy(), oof_sub["y_pred"].to_numpy())
        rows.append({
            "model": m,
            "train_rmse_mean": float(sub["train_rmse"].mean()),
            "train_rmse_std": float(sub["train_rmse"].std(ddof=1)),
            "train_mae_mean": float(sub["train_mae"].mean()),
            "train_mae_std": float(sub["train_mae"].std(ddof=1)),
            "train_r2_mean": float(sub["train_r2"].mean()),
            "train_r2_std": float(sub["train_r2"].std(ddof=1)),
            "val_rmse_mean": float(sub["val_rmse"].mean()),
            "val_rmse_std": float(sub["val_rmse"].std(ddof=1)),
            "val_mae_mean": float(sub["val_mae"].mean()),
            "val_mae_std": float(sub["val_mae"].std(ddof=1)),
            "val_r2_mean": float(sub["val_r2"].mean()),
            "val_r2_std": float(sub["val_r2"].std(ddof=1)),
            "pooled_oof_rmse": pooled["rmse"],
            "pooled_oof_mae": pooled["mae"],
            "pooled_oof_r2": pooled["r2"],
            "pooled_oof_max_ae": pooled["max_ae"],
            "pooled_oof_mape_pct": pooled["mape_pct"],
            "gap_r2_train_minus_val": float(sub["train_r2"].mean() - sub["val_r2"].mean()),
            "gap_rmse_val_minus_train": float(sub["val_rmse"].mean() - sub["train_rmse"].mean()),
            "n_samples": int(len(oof_sub)),
        })
    return pd.DataFrame(rows)


def _run_masked_sensitivity(
    data_path: Path,
    masked_data_path: Path,
    diag_dir: Path,
    progress_log: Path,
    targets: List[str],
    final_base_params: Dict[str, Dict[str, Dict[str, object]]],
    final_meta_params: Dict[str, Dict[str, Dict[str, object]]],
) -> None:
    """Compare flatten(1800-2500) vs mask_exclude(1800-2500) features under identical 5-fold CV."""
    rows = []
    for target in targets:
        X_flat, y_flat, _, _ = _load_target_dataset(data_path, target)
        X_msk, y_msk, _, _ = _load_target_dataset(masked_data_path, target)
        assert np.allclose(y_flat, y_msk, atol=1e-9)

        for variant, X_var in [("flatten_1800_2500", X_flat), ("masked_exclude_1800_2500", X_msk)]:
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            oof_svr = np.zeros(len(y_flat))
            oof_s_mlp = np.zeros(len(y_flat))
            oof_s_svr = np.zeros(len(y_flat))

            for f_idx, (tr_idx, va_idx) in enumerate(kf.split(X_var)):
                X_tr, X_va = X_var[tr_idx], X_var[va_idx]
                y_tr = y_flat[tr_idx]
                bs = MinMaxScaler()
                X_tr_s = bs.fit_transform(X_tr)
                X_va_s = bs.transform(X_va)

                meta_va = np.zeros((len(va_idx), len(STACKING_BASE_MODELS)))
                for j, mkey in enumerate(STACKING_BASE_MODELS):
                    est = build_estimator(mkey, final_base_params[target][mkey], seed=42, is_final=True)
                    est.fit(X_tr_s, y_tr)
                    p_va = est.predict(X_va_s)
                    meta_va[:, j] = p_va
                    if mkey == "SVR":
                        oof_svr[va_idx] = p_va

                meta_tr = generate_inner_oof_matrix(
                    X_tr, y_tr, final_base_params[target], n_splits=5, seed=42 + f_idx, is_final=True
                )
                ms = MinMaxScaler()
                meta_tr_s = ms.fit_transform(meta_tr)
                meta_va_s = ms.transform(meta_va)

                for m_name, buf in [("MLP", oof_s_mlp), ("SVR", oof_s_svr)]:
                    m_est = build_estimator(m_name, final_meta_params[target][m_name], seed=42, is_final=True)
                    m_est.fit(meta_tr_s, y_tr)
                    buf[va_idx] = m_est.predict(meta_va_s)

            for m_label, preds in [("Base-SVR", oof_svr), ("Stacking-MLP", oof_s_mlp), ("Stacking-SVR", oof_s_svr)]:
                met = calculate_metrics(y_flat, preds)
                rows.append({
                    "target": target,
                    "preprocessing_variant": variant,
                    "model": m_label,
                    "oof_r2": met["r2"],
                    "oof_rmse": met["rmse"],
                    "oof_mae": met["mae"],
                })

    pd.DataFrame(rows).to_csv(diag_dir / "r1_issue6_modeling_sensitivity.csv", index=False)
    _log(f"Saved masked-SNV modeling sensitivity table to {diag_dir / 'r1_issue6_modeling_sensitivity.csv'}", progress_log)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict 5x5 Nested CV + Optuna TPE tuning")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to 50-descriptor CSV containing feature columns plus target column(s).",
    )
    parser.add_argument(
        "--masked-data",
        type=Path,
        default=None,
        help="Optional masked-SNV feature CSV for 1800-2500 cm-1 sensitivity comparison.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Root output directory (creates nested_cv/, model_specs/, diagnostics/).",
    )
    parser.add_argument("--n-trials", type=int, default=300)
    parser.add_argument("--max-workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--targets", nargs="+", default=["density", "PP"])
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Feature table not found: {args.data}\n"
            "Prepare a 50-feature + target CSV via `process_main.py`, then pass `--data <path>`."
        )

    results_dir = args.output_dir
    nested_dir = results_dir / "nested_cv"
    specs_dir = results_dir / "model_specs"
    diag_dir = results_dir / "diagnostics"
    progress_log = results_dir / "run_progress.log"
    progress_json = results_dir / "progress.json"

    t_global = time.time()
    for d in [results_dir, nested_dir, specs_dir, diag_dir]:
        d.mkdir(parents=True, exist_ok=True)
    if progress_log.exists():
        progress_log.unlink()

    _log(
        f"=== Starting strict 5x5 Nested CV | n_trials={args.n_trials} | "
        f"max_workers={args.max_workers} | targets={args.targets} ===",
        progress_log,
    )

    datasets: Dict[str, Dict[str, object]] = {}
    for target in args.targets:
        X, y, feat_cols, sample_ids = _load_target_dataset(args.data, target)
        outer_kf = KFold(n_splits=5, shuffle=True, random_state=42)
        outer_splits = list(outer_kf.split(X))
        datasets[target] = {
            "X": X,
            "y": y,
            "feat_cols": feat_cols,
            "sample_ids": sample_ids,
            "outer_splits": outer_splits,
        }
        (nested_dir / target).mkdir(parents=True, exist_ok=True)
        _log(f"Loaded {target}: n={len(y)}, n_features={X.shape[1]}, y_range=[{y.min():.4f}, {y.max():.4f}]", progress_log)

    # STAGE 1: Parallel Level-1 Base Learner Tuning (5 outer + 1 final)
    l1_tasks: List[Tuple] = []
    for target in args.targets:
        X = datasets[target]["X"]
        y = datasets[target]["y"]
        outer_splits = datasets[target]["outer_splits"]

        for f_idx, (tr_idx, _) in enumerate(outer_splits):
            run_id = f"outer_{f_idx}"
            folds_data = make_scaled_folds(X[tr_idx], y[tr_idx], n_splits=5, seed=42 + f_idx)
            for m_i, mkey in enumerate(STACKING_BASE_MODELS):
                seed = 1000 + f_idx * 100 + m_i
                l1_tasks.append((target, run_id, mkey, folds_data, args.n_trials, seed, False))

        folds_full = make_scaled_folds(X, y, n_splits=5, seed=42)
        for m_i, mkey in enumerate(STACKING_BASE_MODELS):
            seed = 2000 + m_i
            l1_tasks.append((target, "final", mkey, folds_full, args.n_trials, seed, True))

    total_l1 = len(l1_tasks)
    _log(f"[Stage 1/4] Submitting {total_l1} Level-1 Optuna studies ({args.n_trials} trials each)...", progress_log)
    _update_progress_json(progress_json, "Stage 1/4: Level-1 Base Tuning", 0, total_l1, 0.0, "starting")

    base_best_params: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {
        t: {f"outer_{i}": {} for i in range(5)} | {"final": {}} for t in args.targets
    }
    base_inner_cv: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {
        t: {f"outer_{i}": {} for i in range(5)} | {"final": {}} for t in args.targets
    }
    convergence_rows: Dict[str, List[Dict[str, object]]] = {t: [] for t in args.targets}

    t_l1 = time.time()
    done_l1 = 0
    with ProcessPoolExecutor(max_workers=args.max_workers) as ex:
        futures = [ex.submit(_tune_worker, tk) for tk in l1_tasks]
        for fut in as_completed(futures):
            target, run_id, mkey, bparams, bval, tr_m, va_m, hist, dt = fut.result()
            done_l1 += 1
            base_best_params[target][run_id][mkey] = bparams
            base_inner_cv[target][run_id][mkey] = {
                "best_inner_rmse": bval,
                "inner_train_metrics": tr_m,
                "inner_val_metrics": va_m,
                "tune_sec": round(dt, 2),
            }
            if hist:
                for row in hist:
                    convergence_rows[target].append({"stage": "Level-1", "model": mkey, **row})
            elapsed = time.time() - t_l1
            eta = (elapsed / done_l1) * (total_l1 - done_l1)
            _log(
                f"[L1 {done_l1:3d}/{total_l1} | {done_l1/total_l1*100:5.1f}% | "
                f"elapsed {_fmt_sec(elapsed)} | ETA {_fmt_sec(eta)}] "
                f"{target}/{run_id}/{mkey}: inner_RMSE={bval:.5f} ({dt:.1f}s)",
                progress_log,
            )
            _update_progress_json(progress_json, "Stage 1/4: Level-1 Base Tuning", done_l1, total_l1, elapsed, f"{target}/{run_id}/{mkey}")

    # STAGE 2: Outer Single-Model Eval + Leak-Free Inner OOF Generation
    _log("[Stage 2/4] Computing outer Level-1 metrics and leak-free inner OOF meta-features...", progress_log)
    oof_tasks = []
    for target in args.targets:
        X = datasets[target]["X"]
        y = datasets[target]["y"]
        for f_idx, (tr_idx, _) in enumerate(datasets[target]["outer_splits"]):
            oof_tasks.append((target, f"outer_{f_idx}", X[tr_idx], y[tr_idx], base_best_params[target][f"outer_{f_idx}"], 42 + f_idx))
        oof_tasks.append((target, "final", X, y, base_best_params[target]["final"], 42))

    oof_train_matrices: Dict[str, Dict[str, np.ndarray]] = {t: {} for t in args.targets}
    with ProcessPoolExecutor(max_workers=min(12, args.max_workers)) as ex:
        for target, run_id, oof_mat in ex.map(_oof_worker, oof_tasks):
            oof_train_matrices[target][run_id] = oof_mat

    meta_test_matrices: Dict[str, Dict[int, np.ndarray]] = {t: {} for t in args.targets}
    base_fold_rows: Dict[str, List[Dict[str, object]]] = {t: [] for t in args.targets}
    base_oof_rows: Dict[str, List[Dict[str, object]]] = {t: [] for t in args.targets}

    for target in args.targets:
        X = datasets[target]["X"]
        y = datasets[target]["y"]
        sample_ids = datasets[target]["sample_ids"]
        for f_idx, (tr_idx, te_idx) in enumerate(datasets[target]["outer_splits"]):
            run_id = f"outer_{f_idx}"
            scaler = MinMaxScaler()
            X_tr_s = scaler.fit_transform(X[tr_idx])
            X_te_s = scaler.transform(X[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]

            meta_te = np.zeros((len(te_idx), len(STACKING_BASE_MODELS)), dtype=float)
            for mkey in ALL_SINGLE_MODELS:
                params = {} if mkey == "LR" else base_best_params[target][run_id][mkey]
                est = build_estimator(mkey, params, seed=42, is_final=True)
                est.fit(X_tr_s, y_tr)
                pred_tr = est.predict(X_tr_s)
                pred_te = est.predict(X_te_s)
                if mkey in STACKING_BASE_MODELS:
                    meta_te[:, STACKING_BASE_MODELS.index(mkey)] = pred_te

                mtr = calculate_metrics(y_tr, pred_tr)
                mte = calculate_metrics(y_te, pred_te)
                base_fold_rows[target].append({
                    "outer_fold": f_idx,
                    "model": mkey,
                    "train_rmse": mtr["rmse"],
                    "train_mae": mtr["mae"],
                    "train_r2": mtr["r2"],
                    "val_rmse": mte["rmse"],
                    "val_mae": mte["mae"],
                    "val_r2": mte["r2"],
                })
                for k, orig_i in enumerate(te_idx):
                    base_oof_rows[target].append({
                        "sample_idx": int(orig_i),
                        "sample_id": sample_ids[orig_i],
                        "outer_fold": f_idx,
                        "model": mkey,
                        "y_true": float(y_te[k]),
                        "y_pred": float(pred_te[k]),
                        "residual": float(y_te[k] - pred_te[k]),
                    })

            meta_test_matrices[target][f_idx] = meta_te

        base_fold_df = pd.DataFrame(base_fold_rows[target])
        base_oof_df = pd.DataFrame(base_oof_rows[target])
        base_sum_df = _summarize_metrics(base_fold_df, base_oof_df, ALL_SINGLE_MODELS)
        base_fold_df.to_csv(nested_dir / target / "base_outer_fold_metrics.csv", index=False)
        base_oof_df.to_csv(nested_dir / target / "base_outer_oof_predictions.csv", index=False)
        base_sum_df.to_csv(nested_dir / target / "base_summary_metrics.csv", index=False)

    # STAGE 3: Parallel Level-2 Meta-Learner Tuning (5 outer + 1 final)
    l2_tasks: List[Tuple] = []
    for target in args.targets:
        y = datasets[target]["y"]
        outer_splits = datasets[target]["outer_splits"]

        for f_idx, (tr_idx, _) in enumerate(outer_splits):
            run_id = f"outer_{f_idx}"
            meta_X_tr = oof_train_matrices[target][run_id]
            folds_meta = make_scaled_folds(meta_X_tr, y[tr_idx], n_splits=5, seed=142 + f_idx)
            for m_i, mkey in enumerate(TUNABLE_META_MODELS):
                seed = 3000 + f_idx * 100 + m_i
                l2_tasks.append((target, run_id, mkey, folds_meta, args.n_trials, seed, False))

        meta_X_full = oof_train_matrices[target]["final"]
        folds_meta_full = make_scaled_folds(meta_X_full, y, n_splits=5, seed=142)
        for m_i, mkey in enumerate(TUNABLE_META_MODELS):
            seed = 4000 + m_i
            l2_tasks.append((target, "final", mkey, folds_meta_full, args.n_trials, seed, True))

    total_l2 = len(l2_tasks)
    _log(f"[Stage 3/4] Submitting {total_l2} Level-2 Optuna studies ({args.n_trials} trials each)...", progress_log)
    meta_best_params: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {
        t: {f"outer_{i}": {} for i in range(5)} | {"final": {}} for t in args.targets
    }
    meta_inner_cv: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {
        t: {f"outer_{i}": {} for i in range(5)} | {"final": {}} for t in args.targets
    }

    t_l2 = time.time()
    done_l2 = 0
    with ProcessPoolExecutor(max_workers=min(args.max_workers, total_l2)) as ex:
        futures = [ex.submit(_tune_worker, tk) for tk in l2_tasks]
        for fut in as_completed(futures):
            target, run_id, mkey, bparams, bval, tr_m, va_m, hist, dt = fut.result()
            done_l2 += 1
            meta_best_params[target][run_id][mkey] = bparams
            meta_inner_cv[target][run_id][mkey] = {
                "best_inner_rmse": bval,
                "inner_train_metrics": tr_m,
                "inner_val_metrics": va_m,
                "tune_sec": round(dt, 2),
            }
            if hist:
                for row in hist:
                    convergence_rows[target].append({"stage": "Level-2", "model": mkey, **row})
            elapsed = time.time() - t_l2
            _log(
                f"[L2 {done_l2:2d}/{total_l2} | {done_l2/total_l2*100:5.1f}%] "
                f"{target}/{run_id}/{mkey}: inner_RMSE={bval:.5f} ({dt:.1f}s)",
                progress_log,
            )

    # STAGE 4: Outer Level-2 Eval + Final Full-Data Bundle + Model Specs
    _log("[Stage 4/4] Evaluating Level-2 outer folds, refitting final models, and exporting specs...", progress_log)
    spec_rows: List[Dict[str, object]] = []
    spec_json: Dict[str, object] = {}
    final_base_params_map: Dict[str, Dict[str, Dict[str, object]]] = {}
    final_meta_params_map: Dict[str, Dict[str, Dict[str, object]]] = {}

    for target in args.targets:
        X = datasets[target]["X"]
        y = datasets[target]["y"]
        feat_cols = datasets[target]["feat_cols"]
        sample_ids = datasets[target]["sample_ids"]
        final_base_params_map[target] = base_best_params[target]["final"]
        final_meta_params_map[target] = meta_best_params[target]["final"]

        meta_fold_rows = []
        meta_oof_rows = []

        for f_idx, (tr_idx, te_idx) in enumerate(datasets[target]["outer_splits"]):
            run_id = f"outer_{f_idx}"
            meta_X_tr = oof_train_matrices[target][run_id]
            meta_X_te = meta_test_matrices[target][f_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            ms = MinMaxScaler()
            meta_X_tr_s = ms.fit_transform(meta_X_tr)
            meta_X_te_s = ms.transform(meta_X_te)

            for mkey in META_MODELS:
                params = {} if mkey == "LR" else meta_best_params[target][run_id][mkey]
                est = build_estimator(mkey, params, seed=42, is_final=True)
                est.fit(meta_X_tr_s, y_tr)
                pred_tr = est.predict(meta_X_tr_s)
                pred_te = est.predict(meta_X_te_s)

                mtr = calculate_metrics(y_tr, pred_tr)
                mte = calculate_metrics(y_te, pred_te)
                meta_fold_rows.append({
                    "outer_fold": f_idx,
                    "model": mkey,
                    "train_rmse": mtr["rmse"],
                    "train_mae": mtr["mae"],
                    "train_r2": mtr["r2"],
                    "val_rmse": mte["rmse"],
                    "val_mae": mte["mae"],
                    "val_r2": mte["r2"],
                })
                for k, orig_i in enumerate(te_idx):
                    meta_oof_rows.append({
                        "sample_idx": int(orig_i),
                        "sample_id": sample_ids[orig_i],
                        "outer_fold": f_idx,
                        "model": mkey,
                        "y_true": float(y_te[k]),
                        "y_pred": float(pred_te[k]),
                        "residual": float(y_te[k] - pred_te[k]),
                    })

        meta_fold_df = pd.DataFrame(meta_fold_rows)
        meta_oof_df = pd.DataFrame(meta_oof_rows)
        meta_sum_df = _summarize_metrics(meta_fold_df, meta_oof_df, META_MODELS)
        meta_fold_df.to_csv(nested_dir / target / "meta_outer_fold_metrics.csv", index=False)
        meta_oof_df.to_csv(nested_dir / target / "meta_outer_oof_predictions.csv", index=False)
        meta_sum_df.to_csv(nested_dir / target / "meta_summary_metrics.csv", index=False)
        pd.DataFrame(convergence_rows[target]).to_csv(nested_dir / target / "optuna_convergence_history.csv", index=False)

        with open(nested_dir / target / "outer_fold_best_params.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base": {f"outer_{i}": base_best_params[target][f"outer_{i}"] for i in range(5)},
                    "meta": {f"outer_{i}": meta_best_params[target][f"outer_{i}"] for i in range(5)},
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        with open(nested_dir / target / "final_models_best_params.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base": base_best_params[target]["final"],
                    "base_inner_cv": base_inner_cv[target]["final"],
                    "meta": meta_best_params[target]["final"],
                    "meta_inner_cv": meta_inner_cv[target]["final"],
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        base_scaler_final = MinMaxScaler()
        X_full_s = base_scaler_final.fit_transform(X)
        fitted_base_list: List[Tuple[str, object]] = []
        target_specs: Dict[str, object] = {"base": {}, "meta": {}}

        lr_base = build_estimator("LR", {}, seed=42, is_final=True).fit(X_full_s, y)
        sp_lr = describe_model_architecture("LR", {}, input_dim=X.shape[1], fitted_model=lr_base)
        target_specs["base"]["LR"] = sp_lr
        spec_rows.append({
            "target": target,
            "stage": "Baseline (not in Stacking)",
            "model": "LR",
            "input_dim": X.shape[1],
            "output_dim": 1,
            "architecture_summary": sp_lr["architecture_summary"],
            "search_space": sp_lr["search_space"],
            "best_params_json": "{}",
            "inner_cv_rmse": np.nan,
        })

        for mkey in STACKING_BASE_MODELS:
            params = base_best_params[target]["final"][mkey]
            est = build_estimator(mkey, params, seed=42, is_final=True)
            est.fit(X_full_s, y)
            fitted_base_list.append((mkey, est))
            sp = describe_model_architecture(mkey, params, input_dim=X.shape[1], fitted_model=est)
            target_specs["base"][mkey] = sp
            spec_rows.append({
                "target": target,
                "stage": "Level-1 Base (in Stacking)",
                "model": mkey,
                "input_dim": X.shape[1],
                "output_dim": 1,
                "architecture_summary": sp["architecture_summary"],
                "search_space": sp["search_space"],
                "best_params_json": json.dumps(params, ensure_ascii=False),
                "inner_cv_rmse": base_inner_cv[target]["final"][mkey]["best_inner_rmse"],
            })

        meta_X_full = oof_train_matrices[target]["final"]
        meta_scaler_final = MinMaxScaler()
        meta_X_full_s = meta_scaler_final.fit_transform(meta_X_full)
        fitted_meta_dict: Dict[str, object] = {}

        for mkey in META_MODELS:
            params = {} if mkey == "LR" else meta_best_params[target]["final"][mkey]
            est = build_estimator(mkey, params, seed=42, is_final=True)
            est.fit(meta_X_full_s, y)
            fitted_meta_dict[mkey] = est
            sp = describe_model_architecture(mkey, params, input_dim=len(STACKING_BASE_MODELS), fitted_model=est)
            target_specs["meta"][mkey] = sp
            inner_rmse = np.nan if mkey == "LR" else meta_inner_cv[target]["final"][mkey]["best_inner_rmse"]
            spec_rows.append({
                "target": target,
                "stage": "Level-2 Meta",
                "model": mkey,
                "input_dim": len(STACKING_BASE_MODELS),
                "output_dim": 1,
                "architecture_summary": sp["architecture_summary"],
                "search_space": sp["search_space"],
                "best_params_json": json.dumps(params, ensure_ascii=False),
                "inner_cv_rmse": inner_rmse,
            })

        spec_json[target] = target_specs
        best_meta_row = meta_sum_df.sort_values("pooled_oof_rmse").iloc[0]

        bundle = {
            "target": target,
            "feature_names": feat_cols,
            "base_order": STACKING_BASE_MODELS,
            "base_scaler": base_scaler_final,
            "base_models": fitted_base_list,
            "meta_scaler": meta_scaler_final,
            "meta_models": fitted_meta_dict,
            "oof_meta_features_full": meta_X_full,
            "y_full": y,
            "best_meta_by_nested_cv": str(best_meta_row["model"]),
            "best_meta_nested_cv_metrics": best_meta_row.to_dict(),
            "base_best_params": base_best_params[target]["final"],
            "meta_best_params": meta_best_params[target]["final"],
        }
        with open(nested_dir / target / "final_models_bundle.pkl", "wb") as f:
            pickle.dump(bundle, f)

        oof_base_df = pd.DataFrame(base_oof_rows[target])
        pivot_oof = oof_base_df.pivot(index="sample_idx", columns="model", values="y_pred")
        pivot_oof["y_true"] = oof_base_df.groupby("sample_idx")["y_true"].first()
        pivot_oof["sample_id"] = oof_base_df.groupby("sample_idx")["sample_id"].first()
        pivot_oof.to_csv(nested_dir / target / "base_outer_oof_matrix.csv")

        _log(
            f"  [Level-2 summary] {target} best meta: {best_meta_row['model']} "
            f"(RMSE={best_meta_row['pooled_oof_rmse']:.5f}, R2={best_meta_row['pooled_oof_r2']:.4f})",
            progress_log,
        )

    pd.DataFrame(spec_rows).to_csv(specs_dir / "final_model_architectures_and_hyperparams.csv", index=False)
    with open(specs_dir / "final_model_architectures_and_hyperparams.json", "w", encoding="utf-8") as f:
        json.dump(spec_json, f, indent=2, ensure_ascii=False)

    if args.masked_data is not None and args.masked_data.exists():
        _run_masked_sensitivity(
            args.data,
            args.masked_data,
            diag_dir,
            progress_log,
            args.targets,
            final_base_params_map,
            final_meta_params_map,
        )

    total_elapsed = time.time() - t_global
    _update_progress_json(progress_json, "DONE", 1, 1, total_elapsed, "completed")
    _log(f"=== ALL DONE in {_fmt_sec(total_elapsed)} ===", progress_log)


if __name__ == "__main__":
    main()
