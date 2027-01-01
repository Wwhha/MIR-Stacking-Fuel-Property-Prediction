"""Leak-free stacking pipeline helpers and complete two-level predictor wrapper."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

from predictions_scripts.models.base_model import (
    STACKING_BASE_MODELS,
    build_estimator,
)


def make_scaled_folds(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Create leak-free CV folds with MinMaxScaler fit ONLY on each training fold."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_idx, va_idx in kf.split(X):
        scaler = MinMaxScaler()
        X_tr_s = scaler.fit_transform(X[tr_idx])
        X_va_s = scaler.transform(X[va_idx])
        folds.append((X_tr_s, X_va_s, y[tr_idx], y[va_idx]))
    return folds


def generate_inner_oof_matrix(
    X: np.ndarray,
    y: np.ndarray,
    base_params_map: Dict[str, Dict[str, object]],
    n_splits: int = 5,
    seed: int = 42,
    base_order: Sequence[str] = STACKING_BASE_MODELS,
    is_final: bool = True,
) -> np.ndarray:
    """Generate leak-free out-of-fold Level-1 predictions (shape: n_samples x len(base_order))."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_samples = X.shape[0]
    oof = np.zeros((n_samples, len(base_order)), dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for tr_idx, va_idx in kf.split(X):
        scaler = MinMaxScaler()
        X_tr_s = scaler.fit_transform(X[tr_idx])
        X_va_s = scaler.transform(X[va_idx])
        y_tr = y[tr_idx]
        for j, mkey in enumerate(base_order):
            est = build_estimator(mkey, base_params_map[mkey], seed=seed, is_final=is_final)
            est.fit(X_tr_s, y_tr)
            oof[va_idx, j] = est.predict(X_va_s)

    return oof


class FullStackingPipeline:
    """Self-contained two-level stacking pipeline (raw 50 features -> scalar prediction).

    Encapsulates:
      1. base_scaler (MinMaxScaler fit on 50 spectral features)
      2. 10 fitted Level-1 base learners
      3. meta_scaler (MinMaxScaler fit on OOF Level-1 predictions)
      4. 1 fitted Level-2 meta-learner
    """

    def __init__(
        self,
        base_scaler: MinMaxScaler,
        base_models: List[Tuple[str, object]],
        meta_scaler: MinMaxScaler,
        meta_model: object,
        meta_name: str,
        feature_names: List[str] | None = None,
    ) -> None:
        self.base_scaler = base_scaler
        self.base_models = base_models
        self.meta_scaler = meta_scaler
        self.meta_model = meta_model
        self.meta_name = meta_name
        self.feature_names = feature_names

    def predict_meta_features(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        X_s = self.base_scaler.transform(X_arr)
        meta_X = np.column_stack([est.predict(X_s) for _, est in self.base_models])
        return meta_X

    def predict(self, X: np.ndarray) -> np.ndarray:
        meta_X = self.predict_meta_features(X)
        meta_X_s = self.meta_scaler.transform(meta_X)
        return np.asarray(self.meta_model.predict(meta_X_s), dtype=float)
