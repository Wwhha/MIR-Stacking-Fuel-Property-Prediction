"""Inference and on-demand SHAP attribution module for the MIR Spectral Prediction GUI.

Loads deployed stacking pipelines (MinMaxScaler -> 10 Level-1 base learners ->
Level-2 meta-learner pipeline) and executes batch prediction and end-to-end SHAP
explanations on 50-dimensional MIR spectral descriptors.
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")

MODELS_DIR = Path(__file__).resolve().parent / "models"

FEATURE_NAMES: List[str] = [
    "720", "911", "937", "964", "1118", "1169", "1197", "1245", "1316",
    "1342", "1365", "1376", "1399", "1437", "1460", "1501", "1624",
    "1743", "1792", "2677", "2748", "2855", "2871", "2955", "3018",
    "720 Area", "911 Area", "937 Area", "964 Area", "1118 Area",
    "1169 Area", "1197 Area", "1245 Area", "1316 Area", "1342 Area",
    "1365 Area", "1376 Area", "1399 Area", "1437 Area", "1460 Area",
    "1501 Area", "1624 Area", "1743 Area", "1792 Area", "2677 Area",
    "2748 Area", "2855 Area", "2871 Area", "2955 Area", "3018 Area",
]


class ModelPipeline:
    """Two-level stacking inference pipeline for a single target property."""

    def __init__(self, target: str, models_dir: Path = MODELS_DIR) -> None:
        self.target = target
        self.models_dir = models_dir
        self.deploy_info: Dict[str, Any] = {}
        self.is_synthetic_demo: bool = False
        self._load_models()

    def _load_models(self) -> None:
        scaler_path = self.models_dir / f"{self.target}_scaler.pkl"
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        base_path = self.models_dir / f"{self.target}_base_models.pkl"
        with open(base_path, "rb") as f:
            self.base_models = pickle.load(f)

        meta_path = self.models_dir / f"{self.target}_meta_model.pkl"
        with open(meta_path, "rb") as f:
            self.meta_model = pickle.load(f)

        info_path = self.models_dir / f"{self.target}_deploy_info.json"
        if info_path.exists():
            with open(info_path, "r", encoding="utf-8") as f:
                self.deploy_info = json.load(f)
            self.is_synthetic_demo = bool(self.deploy_info.get("is_synthetic_demo", False))

        self.base_model_names = [name for name, _ in self.base_models]
        self.n_base_models = len(self.base_models)

    def predict_single(self, features: np.ndarray) -> float:
        """Predict scalar property value from one 50-dimensional feature vector."""
        return float(self.predict_batch(np.asarray(features, dtype=float).reshape(1, -1))[0])

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Predict property values for a batch of (n_samples, 50) feature vectors."""
        arr = np.asarray(features, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        X_scaled = self.scaler.transform(arr)
        n_samples = X_scaled.shape[0]
        stacking_features = np.zeros((n_samples, self.n_base_models), dtype=float)
        for i, (_, model) in enumerate(self.base_models):
            stacking_features[:, i] = model.predict(X_scaled)
        return np.asarray(self.meta_model.predict(stacking_features), dtype=float)


class Predictor:
    """Dual-target predictor for Density at 20 C and Pour Point (PP)."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.density_pipeline: Optional[ModelPipeline] = None
        self.pp_pipeline: Optional[ModelPipeline] = None
        self.ready: bool = False
        self.is_synthetic_demo: bool = False

    def load_models(self) -> bool:
        """Load both target pipelines from disk."""
        try:
            self.density_pipeline = ModelPipeline("density", models_dir=self.models_dir)
            self.pp_pipeline = ModelPipeline("PP", models_dir=self.models_dir)
            self.ready = True
            self.is_synthetic_demo = (
                self.density_pipeline.is_synthetic_demo or self.pp_pipeline.is_synthetic_demo
            )
            return True
        except FileNotFoundError as exc:
            print(
                f"[WARNING] Deployed model artifacts not found ({exc}). "
                "Run `python demo_data/build_demo_models.py` (for synthetic demo) "
                "or `python gui_app/deploy_models.py` (after training on your own data)."
            )
            self.ready = False
            return False
        except Exception as exc:
            print(f"[ERROR] Failed to load model pipelines: {exc}")
            self.ready = False
            return False

    def predict(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Predict both density (g/cm3) and pour point (C)."""
        if not self.ready or self.density_pipeline is None or self.pp_pipeline is None:
            raise RuntimeError("Models are not loaded. Call load_models() first.")
        return {
            "density": self.density_pipeline.predict_batch(features),
            "PP": self.pp_pipeline.predict_batch(features),
        }

    def predict_to_dataframe(
        self,
        features: np.ndarray,
        sample_ids: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Predict both properties and return a formatted summary DataFrame."""
        if sample_ids is None:
            sample_ids = [f"Sample_{i + 1:03d}" for i in range(features.shape[0])]
        results = self.predict(features)
        return pd.DataFrame({
            "Sample": sample_ids,
            "Density (g/cm³)": np.round(results["density"], 4),
            "PP (°C)": np.round(results["PP"], 2),
        })

    def compute_shap_for_sample(
        self,
        sample_features: np.ndarray,
        target: str = "density",
        background: Optional[np.ndarray] = None,
        max_evals: int = 200,
    ) -> pd.DataFrame:
        """Compute end-to-end SHAP attributions for a single sample's 50-D descriptor vector."""
        import shap

        if not self.ready:
            raise RuntimeError("Models are not loaded.")
        pipe = self.density_pipeline if target == "density" else self.pp_pipeline
        if pipe is None:
            raise RuntimeError(f"Pipeline not available for target={target}")

        if background is None:
            bg_csv = self.models_dir / "demo_shap_background.csv"
            if bg_csv.exists():
                background = pd.read_csv(bg_csv)[FEATURE_NAMES].to_numpy(dtype=float)
            else:
                # Fallback deterministic perturbation background around sample
                rng = np.random.default_rng(42)
                base = np.asarray(sample_features, dtype=float).reshape(1, -1)
                background = np.clip(base * rng.uniform(0.7, 1.3, size=(20, base.shape[1])), 0.0, None)

        bg_df = pd.DataFrame(np.asarray(background, dtype=float), columns=FEATURE_NAMES)
        x_df = pd.DataFrame(np.asarray(sample_features, dtype=float).reshape(1, -1), columns=FEATURE_NAMES)

        explainer = shap.Explainer(pipe.predict_batch, bg_df, seed=42)
        sv = explainer(x_df, max_evals=max_evals)
        vals = np.asarray(sv.values[0], dtype=float)
        out = pd.DataFrame({
            "Feature": FEATURE_NAMES,
            "Feature_Value": x_df.iloc[0].to_numpy(dtype=float),
            "SHAP_Value": vals,
            "Abs_SHAP": np.abs(vals),
        }).sort_values("Abs_SHAP", ascending=False).reset_index(drop=True)
        return out


_predictor: Optional[Predictor] = None


def get_predictor() -> Predictor:
    """Return the lazily initialized global Predictor singleton."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
        _predictor.load_models()
    return _predictor
