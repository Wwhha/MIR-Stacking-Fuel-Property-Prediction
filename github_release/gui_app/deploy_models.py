"""Export trained stacking bundles into `gui_app/models/` for local GUI deployment.

Reads `results/nested_cv/{target}/final_models_bundle.pkl` produced by
`predictions_scripts/run_nested_cv.py` on a user-supplied dataset and wraps the
fitted `meta_scaler` and selected `meta_model` in an sklearn `Pipeline` so
`gui_app/predict.py` applies exact Level-2 scaling automatically.

Usage:
    python gui_app/deploy_models.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_NESTED_DIR = PROJECT_ROOT / "results" / "nested_cv"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "models"


def deploy_target(
    target: str,
    nested_dir: Path = DEFAULT_NESTED_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    meta_override: Optional[str] = None,
) -> Dict[str, object]:
    bundle_path = nested_dir / target / "final_models_bundle.pkl"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Missing trained bundle: {bundle_path}\n"
            "Train models on your own dataset with `predictions_scripts/run_nested_cv.py`, "
            "or run `python demo_data/build_demo_models.py` for synthetic demo verification."
        )

    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    best_meta = meta_override or str(bundle["best_meta_by_nested_cv"])
    meta_model_raw = bundle["meta_models"][best_meta]
    meta_pipe = Pipeline([
        ("meta_scaler", bundle["meta_scaler"]),
        ("meta_model", meta_model_raw),
    ])

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{target}_scaler.pkl", "wb") as f:
        pickle.dump(bundle["base_scaler"], f)
    with open(out_dir / f"{target}_base_models.pkl", "wb") as f:
        pickle.dump(bundle["base_models"], f)
    with open(out_dir / f"{target}_meta_model.pkl", "wb") as f:
        pickle.dump(meta_pipe, f)

    info = {
        "target": target,
        "is_synthetic_demo": False,
        "model_origin": "User-trained full-data refit from predictions_scripts/run_nested_cv.py",
        "selected_meta_learner": best_meta,
        "base_model_order": list(bundle["base_order"]),
        "n_base_models": len(bundle["base_models"]),
        "n_features": len(bundle["feature_names"]),
        "meta_scaling": "MinMaxScaler wrapped inside meta_model Pipeline",
        "nested_cv_metrics": bundle["best_meta_nested_cv_metrics"],
    }
    with open(out_dir / f"{target}_deploy_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(
        f"[DEPLOY] {target}: meta={best_meta} | "
        f"Nested CV pooled OOF R2={info['nested_cv_metrics']['pooled_oof_r2']:.4f}, "
        f"RMSE={info['nested_cv_metrics']['pooled_oof_rmse']:.5f}"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy trained stacking models to gui_app/models/")
    parser.add_argument("--nested-dir", type=Path, default=DEFAULT_NESTED_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--targets", nargs="+", default=["density", "PP"])
    args = parser.parse_args()

    for target in args.targets:
        deploy_target(target, nested_dir=args.nested_dir, out_dir=args.out_dir)
    print(f"[DEPLOY DONE] Updated models saved to {args.out_dir}")


if __name__ == "__main__":
    main()
