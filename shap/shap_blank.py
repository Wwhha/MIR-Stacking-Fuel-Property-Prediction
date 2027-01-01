"""End-to-end SHAP interpretability analysis for the two-level stacking pipelines.

Explains the complete refitted stacking pipelines saved by
`predictions_scripts/run_nested_cv.py` using `shap.Explainer(..., seed=42)`.

Outputs under `--output-dir` (default: `results/shap/`):
  - stacking_{meta}_{target}_shap_values.csv
  - stacking_{meta}_{target}_feature_importance.csv
  - table1_area_vs_intensity.csv
  - table2_top15_area_distribution.csv
  - cross_meta_overlap.csv

Usage:
    python shap/shap_blank.py --data data/processed/features_and_targets.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predictions_scripts.models.stacking import FullStackingPipeline

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "features_and_targets.csv"
DEFAULT_NESTED_DIR = ROOT / "results" / "nested_cv"
DEFAULT_OUT_SHAP_DIR = ROOT / "results" / "shap"


def _compute_one_shap(args: Tuple[str, str, Path, Path, Path]) -> Tuple[str, str, str, float]:
    target, meta, data_path, nested_dir, out_shap_dir = args
    t0 = time.time()
    df = pd.read_csv(data_path)
    if target == "PP" and "PP" in df.columns:
        df = df[~df["PP"].isin([-67, -60])].reset_index(drop=True)

    with open(nested_dir / target / "final_models_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    feat_cols: List[str] = bundle["feature_names"]
    X_df = df[feat_cols].copy()

    pipe = FullStackingPipeline(
        base_scaler=bundle["base_scaler"],
        base_models=bundle["base_models"],
        meta_scaler=bundle["meta_scaler"],
        meta_model=bundle["meta_models"][meta],
        meta_name=meta,
        feature_names=feat_cols,
    )

    explainer = shap.Explainer(pipe.predict, X_df, seed=42)
    shap_values = explainer(X_df)

    tag = f"stacking_{meta.lower()}_{target}"
    shap_df = pd.DataFrame(shap_values.values, columns=feat_cols)
    shap_df.to_csv(out_shap_dir / f"{tag}_shap_values.csv", index=False)

    mean_abs = np.abs(shap_values.values).mean(axis=0)
    total = float(np.sum(mean_abs))
    imp_df = (
        pd.DataFrame({
            "Feature": feat_cols,
            "Descriptor_Type": ["Area" if "Area" in c else "Intensity" for c in feat_cols],
            "Mean(|SHAP|)": mean_abs,
            "Share(%)": (mean_abs / total * 100.0) if total > 0 else 0.0,
        })
        .sort_values("Mean(|SHAP|)", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["Rank"] = np.arange(1, len(imp_df) + 1)
    imp_df.to_csv(out_shap_dir / f"{tag}_feature_importance.csv", index=False)

    dt = time.time() - t0
    return target, meta, tag, dt


def _build_summaries(out_shap_dir: Path, targets: List[str], metas: List[str]) -> None:
    t1_rows = []
    t2_rows = []
    top15_sets: Dict[Tuple[str, str], Tuple[set, pd.DataFrame]] = {}

    for target in targets:
        for meta in metas:
            tag = f"stacking_{meta.lower()}_{target}"
            imp = pd.read_csv(out_shap_dir / f"{tag}_feature_importance.csv")
            tot = float(imp["Mean(|SHAP|)"].sum())
            area_tot = float(imp[imp["Descriptor_Type"] == "Area"]["Mean(|SHAP|)"].sum())
            int_tot = tot - area_tot
            t1_rows.append({
                "Target": target,
                "Meta_Learner": meta,
                "Area_Share_pct": round(area_tot / tot * 100.0, 2) if tot > 0 else 0.0,
                "Intensity_Share_pct": round(int_tot / tot * 100.0, 2) if tot > 0 else 0.0,
            })

            top15 = imp.head(15)
            top15_area = top15[top15["Descriptor_Type"] == "Area"]
            t2_rows.append({
                "Target": target,
                "Meta_Learner": meta,
                "Top15_Area_Count": int(len(top15_area)),
                "Top15_Area_Share_of_Total_pct": round(float(top15_area["Mean(|SHAP|)"].sum()) / tot * 100.0, 2) if tot > 0 else 0.0,
                "Top15_Total_Share_of_Total_pct": round(float(top15["Mean(|SHAP|)"].sum()) / tot * 100.0, 2) if tot > 0 else 0.0,
            })
            top15_sets[(target, meta)] = (set(top15["Feature"].tolist()), imp)

    pd.DataFrame(t1_rows).to_csv(out_shap_dir / "table1_area_vs_intensity.csv", index=False)
    pd.DataFrame(t2_rows).to_csv(out_shap_dir / "table2_top15_area_distribution.csv", index=False)

    ov_rows = []
    pairs = [(metas[i], metas[j]) for i in range(len(metas)) for j in range(i + 1, len(metas))]
    for target in targets:
        for m1, m2 in pairs:
            s1, imp1 = top15_sets[(target, m1)]
            s2, imp2 = top15_sets[(target, m2)]
            shared = sorted(s1 & s2)
            t1_sum = float(imp1.head(15)["Mean(|SHAP|)"].sum())
            t2_sum = float(imp2.head(15)["Mean(|SHAP|)"].sum())
            sh1_sum = float(imp1[imp1["Feature"].isin(shared)]["Mean(|SHAP|)"].sum())
            sh2_sum = float(imp2[imp2["Feature"].isin(shared)]["Mean(|SHAP|)"].sum())
            ov_rows.append({
                "Target": target,
                "Meta_Pair": f"{m1}_vs_{m2}",
                "Shared_Top15_Count": int(len(shared)),
                "Shared_Features": "; ".join(shared),
                "Meta1_Shared_Share_of_Top15_pct": round(sh1_sum / t1_sum * 100.0, 2) if t1_sum > 0 else 0.0,
                "Meta2_Shared_Share_of_Top15_pct": round(sh2_sum / t2_sum * 100.0, 2) if t2_sum > 0 else 0.0,
            })
    pd.DataFrame(ov_rows).to_csv(out_shap_dir / "cross_meta_overlap.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end SHAP interpretability analysis")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--nested-dir", type=Path, default=DEFAULT_NESTED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_SHAP_DIR)
    parser.add_argument("--targets", nargs="+", default=["density", "PP"])
    parser.add_argument("--metas", nargs="+", default=["GPR", "MLP", "SVR"])
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Feature dataset not found: {args.data}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (t, m, args.data, args.nested_dir, args.output_dir)
        for t in args.targets
        for m in args.metas
    ]
    print(f"[SHAP] Launching {len(jobs)} full-pipeline SHAP analyses...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.max_workers, len(jobs))) as ex:
        for target, meta, tag, dt in ex.map(_compute_one_shap, jobs):
            print(f"  [SHAP DONE] {tag} ({dt:.1f}s)", flush=True)
    _build_summaries(args.output_dir, args.targets, args.metas)
    print(f"[SHAP DONE] Saved summary tables to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
