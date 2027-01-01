"""Generate publication-grade editable SVG subfigures from `results/`.

Specifications:
  - Multi-column total width = 150 mm (2-col subfig = 75.0 mm, 3-col subfig = 50.0 mm)
  - Exact physical SVG dimensions preserved (`svg.fonttype = 'none'`)
  - Font family: Times New Roman (falls back cleanly to DejaVu Serif if unavailable)
  - Panels requiring restricted sample-level files (Fig. 3, Fig. 6, Fig. 7, Fig. 8,
    Fig. S4a) automatically skip with an informative message when those files are
    not present, while all aggregate-data panels (Fig. 4, Fig. 5, Fig. S1, Fig. S2,
    Fig. S3, Fig. S4b) render directly from the released aggregate summary CSVs.

Usage:
    python sci_fig/generate_r1_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from process_scripts.data_process import (
    EXCLUDE_REGION_DEFAULT,
    preprocess_spectra_masked,
)

# Optional local font registration if user supplies Times New Roman TTFs under fonts/
FONT_DIR = ROOT / "fonts"
for _fn in ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"]:
    _fp = FONT_DIR / _fn
    if _fp.exists():
        font_manager.fontManager.addfont(str(_fp))

MM_TO_IN = 1.0 / 25.4
FONT_TICK = 9.0
FONT_LABEL = 10.0
LW_BORDER = 0.75

COL_CRIMSON = "#BB0506"
COL_RED = "#C40B0C"
COL_GRAY = "#CFD1D1"
COL_PERI = "#D2D7EB"
COL_SAND = "#F0EAD9"
COL_CREAM = "#F5F8F1"
COL_BLUE = "#3C779F"
COL_BLUE_LT = "#5094D5"
COL_TEAL = "#247A70"
COL_DARK = "#222222"

CMAP_SHAP = mcolors.LinearSegmentedColormap.from_list(
    "r1_shap", [COL_BLUE, COL_PERI, COL_CRIMSON], N=256
)
CMAP_CORR = mcolors.LinearSegmentedColormap.from_list(
    "r1_corr", [COL_BLUE, COL_CREAM, COL_CRIMSON], N=256
)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": FONT_TICK,
    "axes.labelsize": FONT_LABEL,
    "axes.titlesize": FONT_TICK,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_TICK,
    "axes.linewidth": LW_BORDER,
    "axes.edgecolor": "black",
    "axes.facecolor": "none",
    "figure.facecolor": "none",
    "savefig.facecolor": "none",
    "savefig.transparent": True,
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": LW_BORDER,
    "ytick.major.width": LW_BORDER,
    "legend.frameon": False,
    "axes.unicode_minus": False,
})

DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "features_and_targets.csv"


class PreviewCollector:
    """Stores per-panel PNG paths for optional 150 mm composite preview rendering."""

    def __init__(self, out_root: Path, preview_dir: Optional[Path]) -> None:
        self.out_root = out_root
        self.preview_dir = preview_dir
        self.panels: Dict[str, List[Path]] = {}
        if preview_dir is not None:
            (preview_dir / "_panels").mkdir(parents=True, exist_ok=True)

    def save(self, fig: mpl.figure.Figure, fig_name: str, panel_letter: str) -> None:
        out_dir = self.out_root / fig_name
        out_dir.mkdir(parents=True, exist_ok=True)
        svg_path = out_dir / f"{fig_name}.{panel_letter}.svg"
        fig.savefig(svg_path, format="svg", transparent=True)
        if self.preview_dir is not None:
            png_path = self.preview_dir / "_panels" / f"{fig_name}.{panel_letter}.png"
            fig.savefig(png_path, format="png", dpi=300, facecolor="white", transparent=False)
            self.panels.setdefault(fig_name, []).append(png_path)
        plt.close(fig)

    def build_composites(self, layouts: Dict[str, Tuple[int, int]]) -> None:
        if self.preview_dir is None:
            return
        from PIL import Image

        for fig_name, (nrows, ncols) in layouts.items():
            paths = sorted(self.panels.get(fig_name, []))
            if not paths:
                continue
            imgs = [Image.open(p).convert("RGB") for p in paths]
            w0, h0 = imgs[0].size
            gap = 12
            canvas = Image.new("RGB", (ncols * w0 + (ncols - 1) * gap, nrows * h0 + (nrows - 1) * gap), (255, 255, 255))
            for idx, im in enumerate(imgs[: nrows * ncols]):
                r, c = divmod(idx, ncols)
                canvas.paste(im, (c * (w0 + gap), r * (h0 + gap)))
            out_p = self.preview_dir / f"{fig_name}_preview.png"
            canvas.save(out_p)


def _add_panel_tag(ax: mpl.axes.Axes, tag: str, x: float = 0.04, y: float = 0.95) -> None:
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=FONT_TICK, fontweight="bold", color="black", ha="left", va="top")


def plot_fig3(results_dir: Path, pc: PreviewCollector) -> None:
    npz_path = results_dir / "preprocessing" / "spectra_raw_and_preprocessed.npz"
    if not npz_path.exists():
        print(f"  [SKIP Fig.3] Restricted spectra archive not present: {npz_path}")
        return
    z = np.load(npz_path, allow_pickle=True)
    wl = z["wavelengths"].astype(float)
    raw = z["raw_spectra_139"].astype(float)
    prep = z["preprocessed_spectra_139"].astype(float)

    for letter, data, tag, is_proc in [("a", raw, "(a)", False), ("b", prep, "(b)", True)]:
        fig = plt.figure(figsize=(75 * MM_TO_IN, 58 * MM_TO_IN))
        ax = fig.add_axes([0.15, 0.22, 0.81, 0.72])
        colors = [COL_BLUE, COL_TEAL, COL_CRIMSON, "#667A8A", "#9B5E5E"]
        for i in range(data.shape[0]):
            ax.plot(wl, data[i], color=colors[i % len(colors)], lw=0.35, alpha=0.45)
        if is_proc:
            ax.axvline(1800, color=COL_RED, lw=0.65, ls="--", alpha=0.85)
            ax.axvline(2500, color=COL_RED, lw=0.65, ls="--", alpha=0.85)
            ymax = float(np.max(data)) * 0.90
            ax.text(2150, ymax * 0.62, "1800–\n2500\ncm$^{-1}$", fontsize=FONT_TICK, color=COL_CRIMSON, ha="center", va="center")
            ax.set_ylim(-0.02 * ymax, ymax * 1.18)
        ax.set_xlim(4000, 400)
        ax.set_xticks([4000, 3400, 2800, 2200, 1600, 1000, 400])
        ax.set_yticks([])
        ax.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=FONT_LABEL, labelpad=3)
        ax.set_ylabel("Absorbance (a.u.)", fontsize=FONT_LABEL, labelpad=4)
        _add_panel_tag(ax, tag, x=0.03, y=0.95)
        pc.save(fig, "Fig.3", letter)


def _plot_polar_compare(
    labels: Sequence[str],
    train_vals: np.ndarray,
    test_vals: np.ndarray,
    metric_label: str,
    vmin: float,
    vmax: float,
    train_col: str,
    test_col: str,
    panel_tag: str,
    pc: PreviewCollector,
    fig_name: str,
    letter: str,
    show_legend: bool = True,
    n_ticks: int = 4,
) -> None:
    fig = plt.figure(figsize=(50 * MM_TO_IN, 50 * MM_TO_IN))
    ax = fig.add_axes([0.24, 0.14, 0.52, 0.52] if len(labels) > 7 else [0.22, 0.14, 0.56, 0.56], projection="polar")
    ax.set_facecolor("none")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

    n = len(labels)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    bar_w = (2 * np.pi / n) * 0.92
    r_hole, r_max = 0.30, 0.80

    def _sc(v: np.ndarray) -> np.ndarray:
        return np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0) * r_max

    tr, te = _sc(np.asarray(train_vals, dtype=float)), _sc(np.asarray(test_vals, dtype=float))
    for i in range(n):
        t, rt, rv = theta[i], tr[i], te[i]
        if rt <= rv:
            ax.bar(t, rt, width=bar_w, bottom=r_hole, color=train_col, edgecolor="#444444", lw=0.65, alpha=0.95, zorder=3)
            ax.bar(t, rv - rt, width=bar_w, bottom=r_hole + rt, color=test_col, edgecolor="#444444", lw=0.65, alpha=0.95, zorder=4)
        else:
            ax.bar(t, rv, width=bar_w, bottom=r_hole, color=test_col, edgecolor="#444444", lw=0.65, alpha=0.95, zorder=3)
            ax.bar(t, rt - rv, width=bar_w, bottom=r_hole + rv, color=train_col, edgecolor="#444444", lw=0.65, alpha=0.95, zorder=4)

    tick_values = np.linspace(vmin, vmax, n_ticks)
    ax.set_yticks(r_hole + (tick_values - vmin) / (vmax - vmin) * r_max)
    ax.set_yticklabels([])
    ax.set_xticks(theta)
    ax.set_xticklabels([])
    ax.grid(True, color="#cfcfcf", lw=0.6, alpha=0.9, zorder=1)
    ax.set_axisbelow(True)
    ax.spines["polar"].set_color("#bbbbbb")
    ax.spines["polar"].set_linewidth(LW_BORDER)
    ax.set_ylim(0, r_hole + r_max + 0.06)

    label_r = r_hole + r_max + 0.14
    for t, lbl in zip(theta, labels):
        deg = np.degrees(t) % 360.0
        ha = "left" if 18 < deg < 162 else ("right" if 198 < deg < 342 else "center")
        va = "bottom" if (deg <= 18 or deg >= 342) else ("top" if 162 <= deg <= 198 else "center")
        ax.text(t, label_r, lbl, fontsize=FONT_TICK, fontweight="bold", color="black", ha=ha, va=va, clip_on=False)

    ax.text(0, 0, metric_label, ha="center", va="center", fontsize=FONT_TICK, fontweight="bold", color="black", zorder=140)
    fmt = ".3f" if (vmax - vmin) <= 0.015 else (".2f" if (vmax - vmin) < 1.0 else ".1f")
    fig.text(0.50, 0.012, f"{vmin:{fmt}}–{vmax:{fmt}}", fontsize=FONT_TICK, color="#333333", ha="center", va="bottom")
    fig.text(0.02, 0.96, panel_tag, fontsize=FONT_TICK, fontweight="bold", va="top", ha="left")
    if show_legend:
        handles = [
            Patch(facecolor=train_col, edgecolor="#444444", lw=0.65, label="CV Training"),
            Patch(facecolor=test_col, edgecolor="#444444", lw=0.65, label="CV Validation"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=1, frameon=False, fontsize=FONT_TICK)
    pc.save(fig, fig_name, letter)


def plot_fig4_and_fig5(results_dir: Path, pc: PreviewCollector) -> None:
    d_base = pd.read_csv(results_dir / "nested_cv" / "density" / "base_summary_metrics.csv").set_index("model")
    p_base = pd.read_csv(results_dir / "nested_cv" / "PP" / "base_summary_metrics.csv").set_index("model")
    d_meta = pd.read_csv(results_dir / "nested_cv" / "density" / "meta_summary_metrics.csv").set_index("model")
    p_meta = pd.read_csv(results_dir / "nested_cv" / "PP" / "meta_summary_metrics.csv").set_index("model")

    single_order = ["AdaBoost", "LR", "Ridge", "Lasso", "LGBM", "GPR", "MLP", "RFR", "SVR", "XGB", "GBR"]
    meta_order = ["LR", "Lasso", "GPR", "MLP", "SVR"]
    d_base, p_base = d_base.loc[single_order], p_base.loc[single_order]
    d_meta, p_meta = d_meta.loc[meta_order], p_meta.loc[meta_order]

    c_r2, c_rmse, c_mae = ("#3C779F", "#A35C72"), ("#8887C8", "#5094D5"), ("#C0908C", "#247A70")
    for letter, df, mname, c_tr, c_va, vmin, vmax, (tc, vc), show_leg in [
        ("a", d_base, "R²", "train_r2_mean", "val_r2_mean", 0.70, 1.00, c_r2, True),
        ("b", d_base, "RMSE", "train_rmse_mean", "val_rmse_mean", 0.000, 0.012, c_rmse, True),
        ("c", d_base, "MAE", "train_mae_mean", "val_mae_mean", 0.000, 0.009, c_mae, True),
        ("d", p_base, "R²", "train_r2_mean", "val_r2_mean", 0.65, 1.00, c_r2, False),
        ("e", p_base, "RMSE", "train_rmse_mean", "val_rmse_mean", 0.0, 5.5, c_rmse, False),
        ("f", p_base, "MAE", "train_mae_mean", "val_mae_mean", 0.0, 4.0, c_mae, False),
    ]:
        _plot_polar_compare(single_order, df[c_tr].to_numpy(), df[c_va].to_numpy(), mname, vmin, vmax, tc, vc, f"({letter})", pc, "Fig.4", letter, show_legend=show_leg)

    for letter, df, mname, c_tr, c_va, vmin, vmax, (tc, vc), show_leg in [
        ("a", d_meta, "R²", "train_r2_mean", "val_r2_mean", 0.88, 1.00, c_r2, True),
        ("b", d_meta, "RMSE", "train_rmse_mean", "val_rmse_mean", 0.002, 0.010, c_rmse, True),
        ("c", d_meta, "MAE", "train_mae_mean", "val_mae_mean", 0.001, 0.007, c_mae, True),
        ("d", p_meta, "R²", "train_r2_mean", "val_r2_mean", 0.80, 0.98, c_r2, False),
        ("e", p_meta, "RMSE", "train_rmse_mean", "val_rmse_mean", 1.8, 4.2, c_rmse, False),
        ("f", p_meta, "MAE", "train_mae_mean", "val_mae_mean", 1.2, 3.0, c_mae, False),
    ]:
        _plot_polar_compare(meta_order, df[c_tr].to_numpy(), df[c_va].to_numpy(), mname, vmin, vmax, tc, vc, f"({letter})", pc, "Fig.5", letter, show_legend=show_leg)


def _plot_error_row(results_dir: Path, target: str, meta: str, letters: Tuple[str, str, str], fig_name: str, pc: PreviewCollector, stats_map: Dict) -> None:
    oof_p = results_dir / "nested_cv" / target / "meta_outer_oof_predictions.csv"
    if not oof_p.exists():
        print(f"  [SKIP {fig_name} {meta}] Sample-level OOF predictions not present: {oof_p}")
        return
    oof = pd.read_csv(oof_p)
    sub = oof[oof["model"] == meta]
    yt, yp = sub["y_true"].to_numpy(dtype=float), sub["y_pred"].to_numpy(dtype=float)
    res = yt - yp
    st = stats_map[target][meta]
    is_dens = target == "density"
    unit = "g/cm$^3$" if is_dens else "°C"
    sc_col = COL_BLUE if meta == "GPR" else COL_TEAL
    l_par, l_res, l_hist = letters

    fig = plt.figure(figsize=(50 * MM_TO_IN, 50 * MM_TO_IN))
    ax = fig.add_axes([0.29, 0.25, 0.65, 0.69])
    if is_dens:
        p_lo, p_hi, ticks = 0.74, 0.90, [0.74, 0.78, 0.82, 0.86, 0.90]
        txt = f"{meta}\nR²={st['r2']:.3f}\nRMSE={st['rmse']:.4f}"
    else:
        p_lo, p_hi, ticks = -50, 10, [-50, -40, -30, -20, -10, 0, 10]
        txt = f"{meta}\nR²={st['r2']:.3f}\nRMSE={st['rmse']:.2f}"
    ax.plot([p_lo, p_hi], [p_lo, p_hi], color=COL_CRIMSON, lw=0.9, ls="--", zorder=2)
    ax.scatter(yt, yp, s=9, color=sc_col, edgecolors="white", linewidths=0.25, alpha=0.88, zorder=3)
    ax.set_xlim(p_lo, p_hi)
    ax.set_ylim(p_lo, p_hi)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(f"Exp. ({unit})", fontsize=FONT_LABEL, labelpad=2)
    ax.set_ylabel(f"Pred. ({unit})", fontsize=FONT_LABEL, labelpad=2)
    _add_panel_tag(ax, f"({l_par})", x=0.05, y=0.96)
    ax.text(0.96, 0.05, txt, transform=ax.transAxes, fontsize=FONT_TICK, ha="right", va="bottom", color=COL_DARK)
    pc.save(fig, fig_name, l_par)

    fig = plt.figure(figsize=(50 * MM_TO_IN, 50 * MM_TO_IN))
    ax = fig.add_axes([0.29, 0.25, 0.65, 0.69])
    sigma, mu = float(st["std_residual_sigma"]), float(st["mean_residual"])
    ax.axhspan(-2 * sigma, 2 * sigma, facecolor="#E4EFE0", edgecolor="none", zorder=0)
    ax.axhline(0.0, color="#222222", lw=0.75, ls="--", zorder=2)
    ax.scatter(yt, res, s=9, color=sc_col, edgecolors="white", linewidths=0.25, alpha=0.88, zorder=3)
    if is_dens:
        ax.set_xlim(0.75, 0.87); ax.set_xticks([0.75, 0.78, 0.81, 0.84, 0.87])
        ax.set_ylim(-0.06, 0.06); ax.set_yticks([-0.06, -0.03, 0.00, 0.03, 0.06])
    else:
        ax.set_xlim(-50, 10); ax.set_xticks([-50, -40, -30, -20, -10, 0, 10])
        ax.set_ylim(-15, 15); ax.set_yticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_xlabel(f"Exp. ({unit})", fontsize=FONT_LABEL, labelpad=2)
    ax.set_ylabel(f"Res. ({unit})", fontsize=FONT_LABEL, labelpad=2)
    _add_panel_tag(ax, f"({l_res})", x=0.05, y=0.96)
    ax.text(0.96, 0.95, f"±2σ:{st['pct_within_2sigma_about_0']:.1f}%", transform=ax.transAxes, fontsize=FONT_TICK, ha="right", va="top", color=COL_DARK)
    pc.save(fig, fig_name, l_res)

    fig = plt.figure(figsize=(50 * MM_TO_IN, 50 * MM_TO_IN))
    ax = fig.add_axes([0.29, 0.25, 0.65, 0.69])
    if is_dens:
        edges = np.linspace(-0.018, 0.018, 10)
        xg = np.linspace(-0.02, 0.02, 300)
        ax.set_xlim(-0.02, 0.02); ax.set_xticks([-0.02, -0.01, 0.00, 0.01, 0.02])
        ax.set_ylim(0.0, 0.40); ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        htxt = f"MAPE:{st['mape_pct_all_or_nonzero']:.2f}%\n±1σ:{st['pct_within_1sigma_about_0']:.1f}%"
    else:
        edges = np.linspace(-15.0, 15.0, 14)
        xg = np.linspace(-15.0, 15.0, 300)
        ax.set_xlim(-15, 15); ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
        ax.set_ylim(0.0, 0.50); ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        htxt = f"±3°C:{st['pct_within_3C']:.1f}%\n±1σ:{st['pct_within_1sigma_about_0']:.1f}%"
    bw = float(edges[1] - edges[0])
    res_in = res[(res >= edges[0]) & (res <= edges[-1])]
    ax.hist(res_in, bins=edges, weights=np.ones_like(res_in) / float(len(res)), color="#5094D5", edgecolor="#222222", linestyle="--", linewidth=0.65, zorder=2)
    ax.plot(xg, bw * norm.pdf(xg, loc=mu, scale=sigma), color=COL_CRIMSON, ls="--", lw=1.0, zorder=4)
    ax.set_xlabel(f"Res. ({unit})", fontsize=FONT_LABEL, labelpad=2)
    ax.set_ylabel("Rel. Freq.", fontsize=FONT_LABEL, labelpad=2)
    _add_panel_tag(ax, f"({l_hist})", x=0.05, y=0.96)
    ax.text(0.96, 0.96, htxt, transform=ax.transAxes, fontsize=FONT_TICK, ha="right", va="top", color=COL_DARK)
    pc.save(fig, fig_name, l_hist)


def plot_fig6_and_fig7(results_dir: Path, pc: PreviewCollector) -> None:
    stats_p = results_dir / "diagnostics" / "r1_issue9_residual_statistics.json"
    if not stats_p.exists():
        return
    with open(stats_p, encoding="utf-8") as f:
        stats_map = json.load(f)
    _plot_error_row(results_dir, "density", "GPR", ("a", "b", "c"), "Fig.6", pc, stats_map)
    _plot_error_row(results_dir, "density", "MLP", ("d", "e", "f"), "Fig.6", pc, stats_map)
    _plot_error_row(results_dir, "PP", "GPR", ("a", "b", "c"), "Fig.7", pc, stats_map)
    _plot_error_row(results_dir, "PP", "MLP", ("d", "e", "f"), "Fig.7", pc, stats_map)


def plot_fig8(results_dir: Path, data_path: Path, pc: PreviewCollector) -> None:
    if not data_path.exists():
        print(f"  [SKIP Fig.8] Feature dataset not present: {data_path}")
        return
    for target, meta, letter in [("density", "GPR", "a"), ("density", "MLP", "b"), ("PP", "GPR", "c"), ("PP", "MLP", "d")]:
        tag = f"stacking_{meta.lower()}_{target}"
        sv_p = results_dir / "shap" / f"{tag}_shap_values.csv"
        if not sv_p.exists():
            print(f"  [SKIP Fig.8.{letter}] Sample-level SHAP matrix not present: {sv_p}")
            continue
        shap_df = pd.read_csv(sv_p)
        imp_df = pd.read_csv(results_dir / "shap" / f"{tag}_feature_importance.csv")
        data_df = pd.read_csv(data_path)
        if target == "PP" and "PP" in data_df.columns:
            data_df = data_df[~data_df["PP"].isin([-67, -60])].reset_index(drop=True)

        top15 = imp_df.head(15)["Feature"].tolist()[::-1]
        rng = np.random.default_rng(42)
        fig = plt.figure(figsize=(75 * MM_TO_IN, 85 * MM_TO_IN))
        ax = fig.add_axes([0.30, 0.14, 0.51, 0.80])
        cax = fig.add_axes([0.835, 0.14, 0.025, 0.80])
        ax.axvline(0.0, color="#666666", lw=0.6, zorder=1)
        for row_idx, feat in enumerate(top15):
            sv = shap_df[feat].to_numpy(dtype=float)
            fv = data_df[feat].to_numpy(dtype=float)
            p5, p95 = np.percentile(fv, 5), np.percentile(fv, 95)
            fv_n = np.clip((fv - p5) / (p95 - p5), 0.0, 1.0) if p95 > p5 else np.full_like(fv, 0.5)
            hist, edges = np.histogram(sv, bins=24)
            bidx = np.clip(np.digitize(sv, edges) - 1, 0, 23)
            offsets = np.zeros_like(sv)
            max_h = max(int(hist.max()), 1)
            for b in range(24):
                idx_b = np.where(bidx == b)[0]
                if len(idx_b) > 1:
                    hs = min(0.36, 0.36 * (len(idx_b) / max_h) ** 0.7)
                    seq = np.linspace(-hs, hs, len(idx_b))
                    rng.shuffle(seq)
                    offsets[idx_b] = seq
            ax.scatter(sv, row_idx + offsets, c=CMAP_SHAP(fv_n), s=5.5, linewidths=0.0, alpha=0.88, zorder=3)
        ax.set_yticks(range(len(top15)))
        ax.set_yticklabels(top15, fontsize=FONT_TICK)
        ax.set_ylim(-0.65, len(top15) - 0.35)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        unit = "g/cm$^3$" if target == "density" else "°C"
        ax.set_xlabel(f"SHAP value ({unit})", fontsize=FONT_LABEL, labelpad=3)
        fig.text(0.03, 0.985, f"({letter}) {meta}", fontsize=FONT_TICK, fontweight="bold", va="top", ha="left")
        sm = mpl.cm.ScalarMappable(cmap=CMAP_SHAP, norm=mpl.colors.Normalize(0, 1))
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
        cb.set_label("Feature value", fontsize=FONT_LABEL, labelpad=-6)
        pc.save(fig, "Fig.8", letter)


def plot_figS1_S2_S3_S4(results_dir: Path, pc: PreviewCollector) -> None:
    # Fig. S1: Learning curves (aggregate CSV)
    for letter, target, ylabel, ylim, yticks in [
        ("a", "density", "RMSE (g/cm$^3$)", (0.004, 0.020), [0.004, 0.008, 0.012, 0.016, 0.020]),
        ("b", "PP", "RMSE (°C)", (2, 10), [2, 4, 6, 8, 10]),
    ]:
        lc_p = results_dir / "diagnostics" / f"r3_issue20_learning_curves_{target}.csv"
        if not lc_p.exists():
            continue
        df = pd.read_csv(lc_p)
        fig = plt.figure(figsize=(75 * MM_TO_IN, 60 * MM_TO_IN))
        ax = fig.add_axes([0.22, 0.20, 0.74, 0.57])
        for mkey, col, ls, mk, lbl in [
            ("Lasso", "#7A7A7A", ":", "s", "Lasso"),
            ("RFR", "#B08D57", "--", "^", "RFR"),
            ("XGB", COL_TEAL, "--", "v", "XGB"),
            ("GBR", COL_BLUE_LT, "-.", "D", "GBR"),
            ("Stacking-GPR", COL_CRIMSON, "-", "o", "Stk-GPR"),
            ("Stacking-MLP", COL_BLUE, "-", "P", "Stk-MLP"),
        ]:
            sub = df[df["model"] == mkey].sort_values("n_train_mean")
            if len(sub):
                ax.plot(sub["n_train_mean"], sub["val_rmse_mean"], color=col, ls=ls, marker=mk, ms=3.2, lw=1.1, label=lbl)
        ax.set_xlim(20, 120); ax.set_xticks([20, 40, 60, 80, 100, 120])
        ax.set_ylim(*ylim); ax.set_yticks(yticks)
        ax.set_xlabel("Training samples (n)", fontsize=FONT_LABEL, labelpad=2)
        ax.set_ylabel(ylabel, fontsize=FONT_LABEL, labelpad=2)
        _add_panel_tag(ax, f"({letter})", x=0.04, y=0.95)
        ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=FONT_TICK)
        pc.save(fig, "Fig.S1", letter)

    # Fig. S2: Optuna convergence (aggregate trial CSV)
    for letter, target, ylabel, ylim, yticks in [
        ("a", "density", "Best RMSE (g/cm$^3$)", (0.004, 0.014), [0.004, 0.006, 0.008, 0.010, 0.012, 0.014]),
        ("b", "PP", "Best RMSE (°C)", (2.5, 5.0), [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]),
    ]:
        cp = results_dir / "nested_cv" / target / "optuna_convergence_history.csv"
        if not cp.exists():
            continue
        df = pd.read_csv(cp)
        fig = plt.figure(figsize=(75 * MM_TO_IN, 60 * MM_TO_IN))
        ax = fig.add_axes([0.22, 0.20, 0.74, 0.57])
        for stage, mkey, col, ls, lbl in [
            ("Level-1", "GBR", COL_BLUE_LT, "--", "L1-GBR"),
            ("Level-1", "XGB", COL_TEAL, "--", "L1-XGB"),
            ("Level-1", "SVR", "#7A7A7A", ":", "L1-SVR"),
            ("Level-2", "GPR", COL_CRIMSON, "-", "L2-GPR"),
            ("Level-2", "MLP", COL_BLUE, "-", "L2-MLP"),
            ("Level-2", "SVR", "#B08D57", "-.", "L2-SVR"),
        ]:
            sub = df[(df["stage"] == stage) & (df["model"] == mkey)].sort_values("trial")
            if len(sub):
                ax.plot(sub["trial"].to_numpy() + 1, sub["best_so_far_rmse"].to_numpy(), color=col, ls=ls, lw=1.1, label=lbl)
        ax.set_xlim(0, 300); ax.set_ylim(*ylim); ax.set_yticks(yticks)
        ax.set_xlabel("Optuna trial", fontsize=FONT_LABEL, labelpad=2)
        ax.set_ylabel(ylabel, fontsize=FONT_LABEL, labelpad=2)
        _add_panel_tag(ax, f"({letter})", x=0.04, y=0.95)
        ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=FONT_TICK)
        pc.save(fig, "Fig.S2", letter)

    # Fig. S3: Base residual correlation heatmap (10x10 aggregate matrix)
    short_labels = ["Rid", "Las", "Ada", "LGB", "GPR", "MLP", "RFR", "SVR", "XGB", "GBR"]
    for letter, target in [("a", "density"), ("b", "PP")]:
        rp = results_dir / "diagnostics" / f"r3_issue20_base_residual_corr_{target}.csv"
        if not rp.exists():
            continue
        cm = pd.read_csv(rp, index_col=0).to_numpy()
        fig = plt.figure(figsize=(75 * MM_TO_IN, 68 * MM_TO_IN))
        ax = fig.add_axes([0.16, 0.21, 0.65, 0.70])
        cax = fig.add_axes([0.83, 0.21, 0.032, 0.70])
        im = ax.imshow(cm, cmap=CMAP_CORR, vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(short_labels))); ax.set_xticklabels(short_labels, rotation=90, fontsize=FONT_TICK)
        ax.set_yticks(range(len(short_labels))); ax.set_yticklabels(short_labels, fontsize=FONT_TICK)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, cax=cax)
        cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.set_label("Pearson $r$", fontsize=FONT_LABEL, labelpad=2)
        fig.text(0.03, 0.96, f"({letter}) {target.capitalize() if target == 'density' else 'PP'}", fontsize=FONT_TICK, fontweight="bold", va="top", ha="left")
        pc.save(fig, "Fig.S3", letter)

    # Fig. S4a (optional, requires raw spectra archive) & S4b (aggregate CSV)
    npz_path = results_dir / "preprocessing" / "spectra_raw_and_preprocessed.npz"
    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=True)
        wl = z["wavelengths"].astype(float)
        raw = z["raw_spectra_139"].astype(float)
        prep_flat = z["preprocessed_spectra_139"].astype(float)
        prep_msk, wl_kept = preprocess_spectra_masked(raw, wl, window_length=5, polyorder=2, baseline_degree=2, exclude_region=EXCLUDE_REGION_DEFAULT)
        mean_flat, mean_msk = prep_flat.mean(axis=0), prep_msk.mean(axis=0)
        m_z, m_k = (wl >= 1700) & (wl <= 2750), (wl_kept >= 1700) & (wl_kept <= 2750)
        fig = plt.figure(figsize=(75 * MM_TO_IN, 60 * MM_TO_IN))
        ax = fig.add_axes([0.19, 0.21, 0.75, 0.63])
        ax.plot(wl[m_z], mean_flat[m_z], color=COL_BLUE, lw=1.2, label="Interpolated")
        ax.plot(wl_kept[m_k & (wl_kept < 1800)], mean_msk[m_k & (wl_kept < 1800)], color=COL_CRIMSON, lw=1.1, ls="--", label="Masked")
        ax.plot(wl_kept[m_k & (wl_kept > 2500)], mean_msk[m_k & (wl_kept > 2500)], color=COL_CRIMSON, lw=1.1, ls="--")
        ax.axvline(1800, color="#666666", lw=0.65, ls=":"); ax.axvline(2500, color="#666666", lw=0.65, ls=":")
        ax.set_xlim(2700, 1700); ax.set_ylim(0.0, 4.0)
        ax.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=FONT_LABEL, labelpad=2)
        ax.set_ylabel("Mean norm. abs.", fontsize=FONT_LABEL, labelpad=2)
        _add_panel_tag(ax, "(a)", x=0.03, y=0.95)
        ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False, fontsize=FONT_TICK)
        pc.save(fig, "Fig.S4", "a")

    cmp_p = results_dir / "shap" / "r1_issue4_1365_1376_before_after_comparison.csv"
    if cmp_p.exists():
        cmp_df = pd.read_csv(cmp_p)
        sub = cmp_df[(cmp_df["Target"] == "density") & (cmp_df["Meta_Learner"].isin(["MLP", "SVR"])) & (cmp_df["Feature"].isin(["1365 Area", "1376 Area"]))]
        labels = ["1365A\n(MLP)", "1376A\n(MLP)", "1365A\n(SVR)", "1376A\n(SVR)"]
        old_vals = [float(sub[(sub["Feature"] == f) & (sub["Meta_Learner"] == m)]["Old_Share_pct"].iloc[0]) for m in ["MLP", "SVR"] for f in ["1365 Area", "1376 Area"]]
        new_vals = [float(sub[(sub["Feature"] == f) & (sub["Meta_Learner"] == m)]["New_Share_pct"].iloc[0]) for m in ["MLP", "SVR"] for f in ["1365 Area", "1376 Area"]]
        fig = plt.figure(figsize=(75 * MM_TO_IN, 60 * MM_TO_IN))
        ax = fig.add_axes([0.19, 0.23, 0.77, 0.61])
        x = np.arange(len(labels)); w = 0.36
        ax.bar(x - w / 2, old_vals, width=w, color=COL_CRIMSON, edgecolor="black", lw=0.5, label="Before fix")
        ax.bar(x + w / 2, new_vals, width=w, color=COL_BLUE, edgecolor="black", lw=0.5, label="After fix")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=FONT_TICK)
        ax.set_ylim(0, 30); ax.set_ylabel("SHAP share (%)", fontsize=FONT_LABEL, labelpad=2)
        _add_panel_tag(ax, "(b)", x=0.03, y=0.96)
        ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False, fontsize=FONT_TICK)
        pc.save(fig, "Fig.S4", "b")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate editable 150 mm publication SVGs")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for SVGs (default: <results-dir>/figures)")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir for composite preview PNGs")
    args = parser.parse_args()

    out_root = args.out_dir or (args.results_dir / "figures")
    out_root.mkdir(parents=True, exist_ok=True)
    pc = PreviewCollector(out_root, args.preview_dir)

    print("[Plotting] Generating available manuscript & SI vector SVG panels...", flush=True)
    plot_fig3(args.results_dir, pc)
    plot_fig4_and_fig5(args.results_dir, pc)
    plot_fig6_and_fig7(args.results_dir, pc)
    plot_fig8(args.results_dir, args.data, pc)
    plot_figS1_S2_S3_S4(args.results_dir, pc)

    pc.build_composites({
        "Fig.3": (1, 2), "Fig.4": (2, 3), "Fig.5": (2, 3), "Fig.6": (2, 3),
        "Fig.7": (2, 3), "Fig.8": (2, 2), "Fig.S1": (1, 2), "Fig.S2": (1, 2),
        "Fig.S3": (1, 2), "Fig.S4": (1, 2),
    })
    print(f"[Plotting DONE] Saved SVG panels under {out_root}", flush=True)


if __name__ == "__main__":
    main()
