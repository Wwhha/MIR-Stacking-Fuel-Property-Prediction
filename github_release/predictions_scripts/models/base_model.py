"""Unified model definitions, Optuna search spaces, and architecture descriptors.

Defines:
  - 10 heterogeneous Level-1 base learners for Stacking:
    Ridge, Lasso, AdaBoost, LGBM, GPR, MLP, RFR, SVR, XGB, GBR
  - 1 unregularized linear baseline (LR) evaluated separately for comparison
    (excluded from Stacking due to multicollinearity variance)
  - 5 candidate Level-2 meta-learners:
    LR, Lasso, GPR, SVR, MLP

All estimators use `n_jobs=1` to avoid thread oversubscription under outer
process-level parallelism.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import optuna
from lightgbm import LGBMRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    DotProduct,
    Matern,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Canonical ordering of the 10 Level-1 base learners used inside Stacking
STACKING_BASE_MODELS: List[str] = [
    "Ridge",
    "Lasso",
    "AdaBoost",
    "LGBM",
    "GPR",
    "MLP",
    "RFR",
    "SVR",
    "XGB",
    "GBR",
]

# All 11 individual models reported in Fig. 4 (LR baseline + 10 Stacking base learners)
ALL_SINGLE_MODELS: List[str] = ["LR"] + STACKING_BASE_MODELS

# All 5 candidate Level-2 meta-learners evaluated in Fig. 5
META_MODELS: List[str] = ["LR", "Lasso", "GPR", "SVR", "MLP"]

# Human-readable search space descriptions matching Supplementary Table S1
SEARCH_SPACE_DESCRIPTIONS: Dict[str, str] = {
    "LR": "No tuned hyperparameters (OLS baseline)",
    "Ridge": "alpha: [1e-4, 3.0] uniform; solver: {svd, cholesky, lsqr, sparse_cg, sag, saga}",
    "Lasso": "alpha: [1e-4, 3.0] uniform; selection: {cyclic, random}",
    "AdaBoost": "learning_rate: [1e-4, 3.0] uniform; loss: {linear, square, exponential}; n_estimators=500",
    "LGBM": (
        "num_leaves: [15, 63] int; max_depth: [3, 10] int; lr: [1e-4, 0.1] log; "
        "min_split_gain: [0, 0.05]; min_child_samples: [1, 30] int; min_child_weight: [1e-5, 1] log; "
        "subsample: [0.7, 1.0]; subsample_freq: [1, 5] int; colsample_bytree: [0.7, 1.0]; "
        "reg_alpha: [0, 1]; reg_lambda: [0, 1]; n_estimators=500"
    ),
    "GPR": (
        "kernel_1, kernel_2: {DotProduct, RBF, WhiteKernel, Matern, RationalQuadratic}; "
        "combination_method: {sum, product}; alpha: [1e-5, 10] log; normalize_y=True"
    ),
    "MLP": (
        "num_layers: [1, 6] int; layer_i: [2, 20] int; alpha: [1e-5, 1] log; "
        "activation: {identity, logistic, tanh, relu}; solver: lbfgs (n<=300) / {lbfgs, adam}; "
        "max_iter=5000 (lbfgs)"
    ),
    "RFR": (
        "max_depth: [1, 30] int; min_samples_split: [2, 20] int; "
        "min_samples_leaf: [1, 20] int; min_weight_fraction_leaf: [0, 0.5]; n_estimators=500"
    ),
    "SVR": "kernel=rbf; C: [1e-3, 1e3] log; gamma: [1e-5, 10] log; epsilon: [1e-5, 10] log",
    "XGB": (
        "lr: [1e-5, 0.1] log; gamma: [1e-5, 10] log; max_depth: [1, 10] int; "
        "subsample: [0.1, 1.0]; colsample_bytree: [0.1, 1.0]; reg_lambda: [0.1, 10]; "
        "reg_alpha: [0.1, 10]; n_estimators=1000"
    ),
    "GBR": (
        "lr: [1e-5, 0.1] uniform; max_depth: [1, 10] int; min_samples_split: [2, 20] int; "
        "min_samples_leaf: [1, 20] int; subsample: [0.1, 1.0]; "
        "min_weight_fraction_leaf: [0.1, 0.2]; alpha: [0.1, 1.0]; n_estimators=1000"
    ),
}

FoldsData = Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


def _make_kernel_instance(name: str):
    if name == "DotProduct":
        return DotProduct()
    if name == "RBF":
        return RBF(length_scale_bounds=(1e-10, 1e6))
    if name == "WhiteKernel":
        return WhiteKernel(noise_level_bounds=(1e-10, 1e6))
    if name == "Matern":
        return Matern(length_scale_bounds=(1e-10, 1e6))
    if name == "RationalQuadratic":
        return RationalQuadratic()
    raise ValueError(f"Unknown GPR kernel: {name}")


def _build_gpr_kernel(kernel_1: str, kernel_2: str, combination_method: str):
    k1 = _make_kernel_instance(kernel_1)
    k2 = _make_kernel_instance(kernel_2)
    return (k1 + k2) if combination_method == "sum" else (k1 * k2)


def build_estimator(
    model_key: str,
    params: Dict[str, object] | None = None,
    seed: int = 42,
    is_final: bool = False,
):
    """Instantiate an sklearn-compatible regressor from canonical model key and Optuna params."""
    p = params or {}
    if model_key == "LR":
        return LinearRegression()
    if model_key == "Ridge":
        return Ridge(
            alpha=float(p["ridge_alpha"]),
            solver=str(p["ridge_solver"]),
            max_iter=20000,
            random_state=seed,
        )
    if model_key == "Lasso":
        return Lasso(
            alpha=float(p["lasso_alpha"]),
            selection=str(p["lasso_selection"]),
            max_iter=20000,
            tol=1e-4,
            random_state=seed,
        )
    if model_key == "AdaBoost":
        return AdaBoostRegressor(
            n_estimators=500,
            learning_rate=float(p["ada_learning_rate"]),
            loss=str(p["ada_loss"]),
            random_state=seed,
        )
    if model_key == "LGBM":
        return LGBMRegressor(
            n_estimators=500,
            num_leaves=int(p["lgb_num_leaves"]),
            max_depth=int(p["lgb_max_depth"]),
            learning_rate=float(p["lgb_learning_rate"]),
            min_split_gain=float(p["lgb_min_split_gain"]),
            min_child_samples=int(p["lgb_min_child_samples"]),
            min_child_weight=float(p["lgb_min_child_weight"]),
            subsample=float(p["lgb_subsample"]),
            subsample_freq=int(p["lgb_subsample_freq"]),
            colsample_bytree=float(p["lgb_colsample_bytree"]),
            reg_alpha=float(p["lgb_reg_alpha"]),
            reg_lambda=float(p["lgb_reg_lambda"]),
            force_col_wise=True,
            n_jobs=1,
            verbosity=-1,
            random_state=seed,
        )
    if model_key == "GPR":
        kernel = _build_gpr_kernel(
            str(p["kernel_1"]),
            str(p["kernel_2"]),
            str(p["combination_method"]),
        )
        return GaussianProcessRegressor(
            kernel=kernel,
            alpha=max(float(p["gauss_alpha"]), 1e-5),
            normalize_y=True,
            n_restarts_optimizer=20 if is_final else 5,
            random_state=seed,
        )
    if model_key == "MLP":
        num_layers = int(p["num_layers"])
        hidden = tuple(int(p[f"layer_{i}"]) for i in range(num_layers))
        solver = str(p.get("mlp_solver", "lbfgs"))
        kwargs = {
            "hidden_layer_sizes": hidden,
            "alpha": float(p["mlp_alpha"]),
            "activation": str(p["mlp_activation"]),
            "solver": solver,
            "max_iter": 5000 if solver == "lbfgs" else 3000,
            "random_state": seed,
        }
        if solver == "adam":
            kwargs["learning_rate_init"] = float(p["mlp_learning_rate_init"])
            kwargs["batch_size"] = int(p["mlp_batch_size"])
            kwargs["n_iter_no_change"] = 30
        return MLPRegressor(**kwargs)
    if model_key == "RFR":
        return RandomForestRegressor(
            n_estimators=500,
            max_depth=int(p["rf_max_depth"]),
            min_samples_split=int(p["rf_min_samples_split"]),
            min_samples_leaf=int(p["rf_samples_leaf"]),
            min_weight_fraction_leaf=float(p["rf_min_weight_fraction_leaf"]),
            n_jobs=1,
            random_state=seed,
        )
    if model_key == "SVR":
        return SVR(
            kernel="rbf",
            C=float(p["svr_C"]),
            gamma=float(p["svr_gamma"]),
            epsilon=float(p["svr_epsilon"]),
        )
    if model_key == "XGB":
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=1000,
            learning_rate=float(p["xgb_learning_rate"]),
            gamma=float(p["xgb_gamma"]),
            max_depth=int(p["xgb_max_depth"]),
            subsample=float(p["xgb_subsample"]),
            colsample_bytree=float(p["xgb_colsample_bytree"]),
            reg_lambda=float(p["xgb_reg_lambda"]),
            reg_alpha=float(p["xgb_reg_alpha"]),
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
    if model_key == "GBR":
        return GradientBoostingRegressor(
            n_estimators=1000,
            learning_rate=float(p["gbdt_learning_rate"]),
            max_depth=int(p["gbdt_max_depth"]),
            min_samples_split=int(p["gbdt_min_samples_split"]),
            min_samples_leaf=int(p["gbdt_min_samples_leaf"]),
            subsample=float(p["gbdt_subsample"]),
            min_weight_fraction_leaf=float(p["gbdt_min_weight_fraction_leaf"]),
            alpha=float(p["gbdt_alpha"]),
            random_state=seed,
        )
    raise ValueError(f"Unknown model key: {model_key}")


def suggest_params(
    model_key: str,
    trial: optuna.Trial,
    min_fold_train_size: int,
) -> Dict[str, object]:
    """Sample hyperparameters matching Supplementary Table S1 search spaces."""
    if model_key == "Ridge":
        return {
            "ridge_alpha": trial.suggest_float("ridge_alpha", 0.0001, 3.0),
            "ridge_solver": trial.suggest_categorical(
                "ridge_solver", ["svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga"]
            ),
        }
    if model_key == "Lasso":
        return {
            "lasso_alpha": trial.suggest_float("lasso_alpha", 0.0001, 3.0),
            "lasso_selection": trial.suggest_categorical("lasso_selection", ["cyclic", "random"]),
        }
    if model_key == "AdaBoost":
        return {
            "ada_learning_rate": trial.suggest_float("ada_learning_rate", 0.0001, 3.0),
            "ada_loss": trial.suggest_categorical("ada_loss", ["linear", "square", "exponential"]),
        }
    if model_key == "LGBM":
        return {
            "lgb_num_leaves": trial.suggest_int("lgb_num_leaves", 15, 63),
            "lgb_max_depth": trial.suggest_int("lgb_max_depth", 3, 10),
            "lgb_learning_rate": trial.suggest_float("lgb_learning_rate", 1e-4, 0.1, log=True),
            "lgb_min_split_gain": trial.suggest_float("lgb_min_split_gain", 0.0, 0.05),
            "lgb_min_child_samples": trial.suggest_int("lgb_min_child_samples", 1, 30),
            "lgb_min_child_weight": trial.suggest_float("lgb_min_child_weight", 1e-5, 1.0, log=True),
            "lgb_subsample": trial.suggest_float("lgb_subsample", 0.7, 1.0),
            "lgb_subsample_freq": trial.suggest_int("lgb_subsample_freq", 1, 5),
            "lgb_colsample_bytree": trial.suggest_float("lgb_colsample_bytree", 0.7, 1.0),
            "lgb_reg_alpha": trial.suggest_float("lgb_reg_alpha", 0.0, 1.0),
            "lgb_reg_lambda": trial.suggest_float("lgb_reg_lambda", 0.0, 1.0),
        }
    if model_key == "GPR":
        k_choices = ["DotProduct", "RBF", "WhiteKernel", "Matern", "RationalQuadratic"]
        return {
            "kernel_1": trial.suggest_categorical("kernel_1", k_choices),
            "kernel_2": trial.suggest_categorical("kernel_2", k_choices),
            "combination_method": trial.suggest_categorical("combination_method", ["sum", "product"]),
            "gauss_alpha": trial.suggest_float("gauss_alpha", 1e-5, 10.0, log=True),
        }
    if model_key == "MLP":
        num_layers = trial.suggest_int("num_layers", 1, 6)
        params: Dict[str, object] = {"num_layers": num_layers}
        for i in range(num_layers):
            params[f"layer_{i}"] = trial.suggest_int(f"layer_{i}", 2, 20)
        params["mlp_alpha"] = trial.suggest_float("mlp_alpha", 1e-5, 1.0, log=True)
        params["mlp_activation"] = trial.suggest_categorical(
            "mlp_activation", ["identity", "logistic", "tanh", "relu"]
        )
        solver_choices = ["lbfgs"] if min_fold_train_size <= 300 else ["lbfgs", "adam"]
        solver = trial.suggest_categorical("mlp_solver", solver_choices)
        params["mlp_solver"] = solver
        if solver == "adam":
            params["mlp_learning_rate_init"] = trial.suggest_float(
                "mlp_learning_rate_init", 1e-5, 1e-1, log=True
            )
            params["mlp_batch_size"] = trial.suggest_int("mlp_batch_size", 16, 128)
        return params
    if model_key == "RFR":
        return {
            "rf_max_depth": trial.suggest_int("rf_max_depth", 1, 30),
            "rf_min_samples_split": trial.suggest_int("rf_min_samples_split", 2, 20),
            "rf_samples_leaf": trial.suggest_int("rf_samples_leaf", 1, 20),
            "rf_min_weight_fraction_leaf": trial.suggest_float("rf_min_weight_fraction_leaf", 0.0, 0.5),
        }
    if model_key == "SVR":
        return {
            "svr_C": trial.suggest_float("svr_C", 1e-3, 1e3, log=True),
            "svr_gamma": trial.suggest_float("svr_gamma", 1e-5, 10.0, log=True),
            "svr_epsilon": trial.suggest_float("svr_epsilon", 1e-5, 10.0, log=True),
        }
    if model_key == "XGB":
        return {
            "xgb_learning_rate": trial.suggest_float("xgb_learning_rate", 1e-5, 1e-1, log=True),
            "xgb_gamma": trial.suggest_float("xgb_gamma", 1e-5, 10.0, log=True),
            "xgb_max_depth": trial.suggest_int("xgb_max_depth", 1, 10),
            "xgb_subsample": trial.suggest_float("xgb_subsample", 0.1, 1.0),
            "xgb_colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.1, 1.0),
            "xgb_reg_lambda": trial.suggest_float("xgb_reg_lambda", 0.1, 10.0),
            "xgb_reg_alpha": trial.suggest_float("xgb_reg_alpha", 0.1, 10.0),
        }
    if model_key == "GBR":
        return {
            "gbdt_learning_rate": trial.suggest_float("gbdt_learning_rate", 1e-5, 1e-1),
            "gbdt_max_depth": trial.suggest_int("gbdt_max_depth", 1, 10),
            "gbdt_min_samples_split": trial.suggest_int("gbdt_min_samples_split", 2, 20),
            "gbdt_min_samples_leaf": trial.suggest_int("gbdt_min_samples_leaf", 1, 20),
            "gbdt_subsample": trial.suggest_float("gbdt_subsample", 0.1, 1.0),
            "gbdt_min_weight_fraction_leaf": trial.suggest_float("gbdt_min_weight_fraction_leaf", 0.1, 0.2),
            "gbdt_alpha": trial.suggest_float("gbdt_alpha", 0.1, 1.0),
        }
    raise ValueError(f"Model {model_key} is not tunable.")


def evaluate_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, float]:
    model.fit(X_train, y_train)
    pred_tr = model.predict(X_train)
    pred_va = model.predict(X_val)
    return {
        "train_rmse": float(root_mean_squared_error(y_train, pred_tr)),
        "train_r2": float(r2_score(y_train, pred_tr)),
        "train_mae": float(mean_absolute_error(y_train, pred_tr)),
        "test_rmse": float(root_mean_squared_error(y_val, pred_va)),
        "test_r2": float(r2_score(y_val, pred_va)),
        "test_mae": float(mean_absolute_error(y_val, pred_va)),
    }


def make_objective(model_key: str, folds_data: FoldsData, seed: int = 42):
    """Create a deterministic Optuna objective function returning mean inner-CV RMSE."""
    min_train_n = min(len(y_tr) for _, _, y_tr, _ in folds_data)
    penalty_rmse = 1e6

    def _objective(trial: optuna.Trial) -> float:
        params = suggest_params(model_key, trial, min_fold_train_size=min_train_n)

        # Skip numerically singular DotProduct + DotProduct kernel combination
        if (
            model_key == "GPR"
            and params["combination_method"] == "sum"
            and params["kernel_1"] == "DotProduct"
            and params["kernel_2"] == "DotProduct"
        ):
            trial.set_user_attr("failed_reason", "Skip DotProduct + DotProduct")
            trial.set_user_attr("train_metrics", {"rmse": penalty_rmse, "r2": -1e9, "mae": penalty_rmse})
            trial.set_user_attr("test_metrics", {"rmse": penalty_rmse, "r2": -1e9, "mae": penalty_rmse})
            return penalty_rmse

        tr_rmse, tr_r2, tr_mae = [], [], []
        va_rmse, va_r2, va_mae = [], [], []
        for X_tr, X_va, y_tr, y_va in folds_data:
            model = build_estimator(model_key, params, seed=seed, is_final=False)
            try:
                m = evaluate_model(model, X_tr, y_tr, X_va, y_va)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
                trial.set_user_attr("failed_reason", f"{type(exc).__name__}: {exc}")
                trial.set_user_attr("train_metrics", {"rmse": penalty_rmse, "r2": -1e9, "mae": penalty_rmse})
                trial.set_user_attr("test_metrics", {"rmse": penalty_rmse, "r2": -1e9, "mae": penalty_rmse})
                return penalty_rmse
            if not (np.isfinite(m["test_rmse"]) and np.isfinite(m["train_rmse"])):
                return penalty_rmse
            tr_rmse.append(m["train_rmse"])
            tr_r2.append(m["train_r2"])
            tr_mae.append(m["train_mae"])
            va_rmse.append(m["test_rmse"])
            va_r2.append(m["test_r2"])
            va_mae.append(m["test_mae"])

        trial.set_user_attr(
            "train_metrics",
            {"rmse": float(np.mean(tr_rmse)), "r2": float(np.mean(tr_r2)), "mae": float(np.mean(tr_mae))},
        )
        trial.set_user_attr(
            "test_metrics",
            {"rmse": float(np.mean(va_rmse)), "r2": float(np.mean(va_r2)), "mae": float(np.mean(va_mae))},
        )
        return float(np.mean(va_rmse))

    return _objective


def describe_model_architecture(
    model_key: str,
    params: Dict[str, object] | None,
    input_dim: int,
    fitted_model=None,
) -> Dict[str, object]:
    """Generate an explicit human-readable architecture & hyperparameter specification."""
    p = params or {}
    if model_key == "MLP":
        num_layers = int(p["num_layers"])
        hidden = tuple(int(p[f"layer_{i}"]) for i in range(num_layers))
        layer_str = " -> ".join([str(input_dim)] + [str(h) for h in hidden] + ["1"])
        arch = (
            f"Input({input_dim}) -> Hidden{hidden} ({num_layers} layers) -> Output(1); "
            f"full={layer_str}; activation={p['mlp_activation']}; solver={p.get('mlp_solver', 'lbfgs')}; "
            f"max_iter={5000 if p.get('mlp_solver', 'lbfgs') == 'lbfgs' else 3000}"
        )
    elif model_key == "GPR":
        op = "+" if p["combination_method"] == "sum" else "*"
        fitted_k = str(getattr(fitted_model, "kernel_", "")) if fitted_model is not None else ""
        arch = f"Kernel: {p['kernel_1']} {op} {p['kernel_2']}; normalize_y=True; n_restarts=20"
        if fitted_k:
            arch += f"; fitted_kernel={fitted_k}"
    elif model_key == "SVR":
        n_sv = int(len(fitted_model.support_)) if fitted_model is not None and hasattr(fitted_model, "support_") else None
        arch = f"RBF-kernel SVR; input_dim={input_dim}" + (f"; n_support_vectors={n_sv}" if n_sv is not None else "")
    elif model_key == "LR":
        arch = f"OLS LinearRegression; input_dim={input_dim}; fit_intercept=True"
    elif model_key in ("Ridge", "Lasso"):
        arch = f"{model_key}; input_dim={input_dim}; max_iter=20000"
    elif model_key == "AdaBoost":
        arch = f"AdaBoostRegressor(DecisionTree base); n_estimators=500; input_dim={input_dim}"
    elif model_key == "RFR":
        arch = f"RandomForestRegressor; n_estimators=500; input_dim={input_dim}"
    elif model_key == "LGBM":
        arch = f"LGBMRegressor; n_estimators=500; input_dim={input_dim}"
    elif model_key == "XGB":
        arch = f"XGBRegressor(reg:squarederror); n_estimators=1000; input_dim={input_dim}"
    elif model_key == "GBR":
        arch = f"GradientBoostingRegressor; n_estimators=1000; input_dim={input_dim}"
    else:
        arch = f"{model_key}; input_dim={input_dim}"

    return {
        "model": model_key,
        "input_dim": int(input_dim),
        "output_dim": 1,
        "architecture_summary": arch,
        "search_space": SEARCH_SPACE_DESCRIPTIONS.get(model_key, ""),
        "best_params": p,
    }
