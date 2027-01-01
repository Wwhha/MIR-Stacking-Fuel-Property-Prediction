"""Local, deterministic Optuna optimization utilities and regression metrics.

Uses an in-memory `TPESampler(multivariate=True, group=True, seed=seed)` so all
hyperparameter tuning runs are locally reproducible with fixed random seeds.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# Silence verbose per-trial Optuna logs in parallel workers
optuna.logging.set_verbosity(optuna.logging.ERROR)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, R2, MaxAE, and safe MAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    max_ae = float(np.max(np.abs(err)))
    nonzero = y_true != 0
    if np.all(nonzero):
        mape = float(np.mean(np.abs(err / y_true)) * 100.0)
    elif np.any(nonzero):
        mape = float(np.mean(np.abs(err[nonzero] / y_true[nonzero])) * 100.0)
    else:
        mape = float("nan")
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "max_ae": max_ae,
        "mape_pct": mape,
    }


def optimize_model_local(
    study_name: str,
    objective_func: Callable[[optuna.Trial], float],
    n_trials: int = 300,
    seed: int = 42,
    record_history: bool = False,
) -> Tuple[Dict[str, object], optuna.trial.FrozenTrial, List[Dict[str, object]]]:
    """Run a deterministic local in-memory Optuna TPE study (multivariate + grouped)."""
    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, seed=seed)
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
    )
    study.optimize(objective_func, n_trials=n_trials, n_jobs=1, show_progress_bar=False)

    history: List[Dict[str, object]] = []
    if record_history:
        best_so_far = float("inf")
        for tr in study.trials:
            if tr.value is not None and tr.value < best_so_far:
                best_so_far = float(tr.value)
            val = float(tr.value) if tr.value is not None else float("nan")
            history.append({
                "trial": int(tr.number),
                "value_rmse": val,
                "best_so_far_rmse": best_so_far if np.isfinite(best_so_far) else float("nan"),
            })

    best_trial = study.best_trial
    return dict(best_trial.params), best_trial, history
