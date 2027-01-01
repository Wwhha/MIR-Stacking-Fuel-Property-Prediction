"""MIR Spectral Prediction System (Streamlit Local GUI)
====================================================
ATR-FTIR spectroscopy-based prediction of Density (20 C) and Pour Point (PP)
using a two-level heterogeneous stacking ensemble framework.

Manuscript 5x5 Nested CV benchmark architectures:
  - Density (20 C): 10 Level-1 base learners + Stacking-GPR meta-learner
                    (Pooled OOF R² = 0.9625, RMSE = 0.00580 g/cm³, MAPE = 0.47%)
  - Pour Point:     10 Level-1 base learners + Stacking-MLP meta-learner
                    (Pooled OOF R² = 0.8825, RMSE = 3.28 °C, 72.3% within ±3 °C)

Note on Public Release Confidentiality:
  By default, this public repository ships purely synthetic demo weights
  (`is_synthetic_demo = true`) trained exclusively on idealized synthetic
  Gaussian/Lorentzian spectra so reviewers and users can test the complete
  preprocessing, prediction, visualization, SHAP attribution, and CSV export
  workflow with zero confidential industrial sample leakage.
"""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ── Relative Paths ─────────────────────────────────────────
GUI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GUI_DIR.parent
DEMO_CSV_PATH = PROJECT_ROOT / "demo_data" / "synthetic_demo_spectra.csv"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from feature_extract import (
    REFERENCE_WAVENUMBERS,
    extract_features_batch,
    get_feature_names,
    parse_spectra_input,
    preprocess_spectra,
)
from predict import get_predictor

# ── Page Configuration ─────────────────────────────────────
st.set_page_config(
    page_title="MIR Spectral Prediction",
    page_icon=" ",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Optional Local Font Registration (Graceful Fallback) ───
FONT_PATH = PROJECT_ROOT / "fonts" / "times.ttf"
FONT_BOLD_PATH = PROJECT_ROOT / "fonts" / "timesbd.ttf"


def _init_fonts() -> str:
    if FONT_PATH.exists():
        fm.fontManager.addfont(str(FONT_PATH))
        if FONT_BOLD_PATH.exists():
            fm.fontManager.addfont(str(FONT_BOLD_PATH))
        return fm.FontProperties(fname=str(FONT_PATH)).get_name()
    return "DejaVu Serif"


FONT_NAME = _init_fonts()

matplotlib.rcParams.update({
    "font.family": [FONT_NAME, "Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.linewidth": 1.8,
    "axes.edgecolor": "black",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "mathtext.fontset": "stix",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_RAW = "#5a9bc7"
C_PREP = "#c97080"
C_REF = "#7e8aa2"
C_POS = "#c97080"
C_NEG = "#5a9bc7"

st.markdown("""
<style>
    .stApp { font-family: 'Times New Roman', Georgia, serif; }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Times New Roman', Georgia, serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.3px;
    }
    .header-divider {
        height: 1px;
        background: linear-gradient(90deg, #c9a96e 0%, #30363d 100%);
        margin: 12px 0 18px 0;
    }
    .demo-banner {
        background: #2b2111;
        border: 1px solid #d29922;
        border-left: 5px solid #e3b341;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 18px;
        color: #f0d799;
        font-size: 14px;
        line-height: 1.5;
    }
    .pred-card {
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 20px 22px;
        margin: 12px 0;
        background: #161b22;
    }
    .pred-card.density { border-left: 4px solid #7eb8da; }
    .pred-card.pp      { border-left: 4px solid #c9a96e; }
    .pred-card .label {
        font-size: 13px;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }
    .pred-card .value {
        font-size: 42px;
        font-weight: 700;
        color: #e6edf3;
        line-height: 1.15;
    }
    .pred-card .unit {
        font-size: 14px;
        color: #8b949e;
        margin-top: 2px;
    }
    .info-panel {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 18px 20px;
        margin: 10px 0;
    }
    .info-panel h4 { color: #e6edf3; margin-bottom: 6px; font-size: 15px; }
    .info-panel p, .info-panel li { color: #b0b8c4; font-size: 14px; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)


def init_state() -> None:
    defaults = {
        "spectra": None,
        "wavelengths": None,
        "sample_ids": None,
        "preprocessed": None,
        "features": None,
        "predictions": None,
        "predictor_ready": False,
        "selected_sample": 0,
        "data_loaded": False,
        "shap_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_resource
def load_predictor():
    predictor = get_predictor()
    return predictor, predictor.ready


def run_pipeline(data: np.ndarray, wavelengths: Optional[np.ndarray] = None) -> bool:
    try:
        spectra, wl, ids = parse_spectra_input(data, wavelengths)
        if spectra.shape[0] == 0:
            st.error("No valid spectral data detected.")
            return False
        if wl.shape[0] < 10:
            st.error("Insufficient wavenumber points. Please check the data format.")
            return False

        st.session_state.spectra = spectra
        st.session_state.wavelengths = wl
        st.session_state.sample_ids = ids
        st.session_state.shap_cache = {}

        with st.spinner("Preprocessing spectra (baseline correction, SG smoothing, SNV) ..."):
            prep = preprocess_spectra(spectra, wl)
            st.session_state.preprocessed = prep

        with st.spinner("Extracting features (25 peak intensities + 25 peak areas) ..."):
            feats = extract_features_batch(prep, wl)
            st.session_state.features = feats

        predictor, ready = load_predictor()
        st.session_state.predictor_ready = ready
        if not ready:
            st.warning(
                "Prediction models not found. Run `python demo_data/build_demo_models.py` "
                "(synthetic demo) or `python gui_app/deploy_models.py` (user-trained models)."
            )
        else:
            with st.spinner("Running stacking ensemble inference ..."):
                st.session_state.predictions = predictor.predict_to_dataframe(feats, ids)

        st.session_state.data_loaded = True
        return True
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        return False


def _style_ax(ax, xlabel=None, ylabel=None) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
        spine.set_color("black")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def plot_single_comparison(idx: int):
    raw = st.session_state.spectra[idx]
    prep = st.session_state.preprocessed[idx]
    wl = st.session_state.wavelengths
    name = st.session_state.sample_ids[idx]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    fig.patch.set_facecolor("white")

    ax0.plot(wl, raw, color=C_RAW, linewidth=1.05, alpha=0.93)
    ax0.set_title(f"Raw  —  {name}", fontweight="bold", fontsize=13)
    _style_ax(ax0, xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Absorbance")
    ax0.set_xlim(4000, 400)

    ax1.plot(wl, prep, color=C_PREP, linewidth=1.05, alpha=0.93)
    for ref_wl in REFERENCE_WAVENUMBERS:
        ax1.axvline(ref_wl, color=C_REF, linestyle="--", linewidth=0.5, alpha=0.40)
    ax1.set_title(f"Preprocessed  —  {name}", fontweight="bold", fontsize=13)
    _style_ax(ax1, xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Norm. Absorbance (SNV)")
    ax1.set_xlim(4000, 400)

    fig.tight_layout(pad=2.0)
    return fig


def plot_all_overlay():
    prep = st.session_state.preprocessed
    wl = st.session_state.wavelengths
    n = prep.shape[0]

    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    fig.patch.set_facecolor("white")
    for i in range(n):
        alpha = max(0.15, 1.0 / (n ** 0.5))
        ax.plot(wl, prep[i], color=C_PREP, linewidth=0.75, alpha=alpha)
    for ref_wl in REFERENCE_WAVENUMBERS:
        ax.axvline(ref_wl, color=C_REF, linestyle="--", linewidth=0.45, alpha=0.35)
    ax.set_title(f"Preprocessed Spectra Overlay (n = {n})", fontweight="bold", fontsize=13)
    _style_ax(ax, xlabel=r"Wavenumber (cm$^{-1}$)", ylabel="Norm. Absorbance (SNV)")
    ax.set_xlim(4000, 400)
    fig.tight_layout()
    return fig


def plot_shap_bars(shap_df: pd.DataFrame, target_label: str, unit: str):
    top = shap_df.head(10).iloc[::-1]
    colors = [C_POS if v >= 0 else C_NEG for v in top["SHAP_Value"]]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    fig.patch.set_facecolor("white")
    ax.barh(top["Feature"], top["SHAP_Value"], color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax.set_title(f"Top-10 SHAP Attributions — {target_label}", fontweight="bold", fontsize=12)
    _style_ax(ax, xlabel=f"SHAP contribution ({unit})")
    fig.tight_layout()
    return fig


def main() -> None:
    init_state()
    predictor, ready = load_predictor()

    st.title("MIR Spectral Prediction System")
    st.markdown(
        "ATR-FTIR spectroscopy-based prediction of **Density (20 °C)** and **Pour Point (PP)** "
        "via two-level heterogeneous stacking ensemble learning."
    )
    st.markdown('<div class="header-divider"></div>', unsafe_allow_html=True)

    if ready and predictor.is_synthetic_demo:
        st.markdown(
            '<div class="demo-banner">'
            "<b>SYNTHETIC DEMO MODE ACTIVE:</b> The currently loaded weights in "
            "<code>gui_app/models/</code> were trained exclusively on idealized synthetic "
            "Gaussian/Lorentzian ATR-FTIR spectra for software verification and workflow "
            "demonstration. They contain <b>zero</b> confidential industrial fuel data and "
            "produce demonstration-only outputs. To deploy on experimental laboratory data, "
            "retrain via <code>predictions_scripts/run_nested_cv.py</code> and run "
            "<code>gui_app/deploy_models.py</code>."
            "</div>",
            unsafe_allow_html=True,
        )

    with st.sidebar:
        st.header("Data Input")
        input_mode = st.radio(
            "Input method",
            ["Load Synthetic Demo", "Upload File", "Manual Paste"],
            help="Use built-in synthetic demo spectra or upload Excel (.xlsx), CSV (.csv), or TXT (.txt).",
        )

        uploaded_data = None
        manual_wl = None

        if input_mode == "Load Synthetic Demo":
            st.markdown(
                '<p style="color:#8b949e;font-size:13px;margin-bottom:6px;">'
                "Loads 5 purely synthetic ATR-FTIR spectra from "
                "<code>demo_data/synthetic_demo_spectra.csv</code> (NOT experimental data).</p>",
                unsafe_allow_html=True,
            )
            if DEMO_CSV_PATH.exists():
                df_demo = pd.read_csv(DEMO_CSV_PATH, header=None)
                uploaded_data = df_demo.values
                st.info(
                    f"Ready: synthetic_demo_spectra.csv "
                    f"({df_demo.shape[0] - 1} synthetic spectra x {df_demo.shape[1] - 1} wavenumbers)"
                )
            else:
                st.error(f"Demo file not found: {DEMO_CSV_PATH}")

        elif input_mode == "Upload File":
            st.markdown(
                '<p style="color:#8b949e;font-size:13px;margin-bottom:4px;">'
                "First row = wavenumbers, subsequent rows = sample spectra.<br>"
                "Optional: first column = sample identifiers.</p>",
                unsafe_allow_html=True,
            )
            uf = st.file_uploader("Choose a file", type=["xlsx", "csv", "txt"], label_visibility="collapsed")
            if uf is not None:
                try:
                    if uf.name.endswith(".xlsx"):
                        df = pd.read_excel(uf, header=None)
                    elif uf.name.endswith(".csv"):
                        df = pd.read_csv(uf, header=None)
                    else:
                        df = pd.read_csv(uf, header=None, sep=r"\s+|\t|,")
                    uploaded_data = df.values
                    st.success(f"Loaded *{uf.name}* ({df.shape[0]} rows x {df.shape[1]} columns)")
                except Exception as exc:
                    st.error(f"Failed to read file: {exc}")

        else:
            pasted = st.text_area(
                "Paste data",
                height=160,
                placeholder="3998.0  3996.5  3994.0  ...\n0.123   0.145   0.132   ...",
                label_visibility="collapsed",
            )
            sep_wl = st.checkbox("First row contains wavenumbers", value=True)
            if pasted.strip():
                try:
                    df = pd.read_csv(StringIO(pasted), header=None, sep=r",|\s+|\t")
                    if not sep_wl:
                        manual_wl = df.iloc[0, :].values
                        df = df.iloc[1:, :]
                    uploaded_data = df.values
                    st.success(f"Parsed {uploaded_data.shape[0]} rows, {uploaded_data.shape[1]} columns")
                except Exception as exc:
                    st.error(f"Parse error: {exc}")

        st.divider()
        col_a, col_b = st.columns([3, 1])
        with col_a:
            do_analyze = st.button(
                "Analyze Spectra",
                type="primary",
                use_container_width=True,
                disabled=(uploaded_data is None),
            )
        with col_b:
            if st.session_state.data_loaded:
                st.button("Clear", on_click=lambda: st.session_state.clear(), use_container_width=True)

        if do_analyze and uploaded_data is not None:
            run_pipeline(uploaded_data, manual_wl)

        if st.session_state.data_loaded:
            st.divider()
            st.header("Sample Inspector")
            n = len(st.session_state.sample_ids)
            idx = st.selectbox(
                "Select sample to inspect",
                range(n),
                format_func=lambda i: f"[{i + 1}/{n}]  {st.session_state.sample_ids[i]}",
                key="sample_selector",
            )
            st.session_state.selected_sample = int(idx)

    if not st.session_state.data_loaded:
        _, col2, _ = st.columns([1, 2, 1])
        with col2:
            st.markdown("""
            <div class="info-panel">
            <h4>Getting Started</h4>
            <p>Select <b>Load Synthetic Demo</b> or upload an ATR-FTIR spectral matrix from the sidebar, then click <b>Analyze Spectra</b>.</p>
            <p><b>Processing &amp; Modeling Pipeline:</b></p>
            <ol>
              <li>Spectral preprocessing (2nd-order polynomial baseline correction &rarr; Savitzky&ndash;Golay smoothing &rarr; 1800&ndash;2500 cm<sup>&minus;1</sup> linear interpolation &rarr; SNV normalization)</li>
              <li>Non-overlapping peak matching &amp; integration (25 peak intensities + 25 peak areas)</li>
              <li>Two-level stacking inference (10 Level-1 base learners + GPR meta-learner for Density, MLP meta-learner for Pour Point)</li>
              <li>On-demand end-to-end SHAP feature attribution and CSV export</li>
            </ol>
            </div>
            """, unsafe_allow_html=True)
        return

    L, R = st.columns([5.5, 4.5])
    with L:
        st.subheader("Spectral Visualization")
        fig1 = plot_single_comparison(st.session_state.selected_sample)
        st.pyplot(fig1)
        plt.close(fig1)
        fig2 = plot_all_overlay()
        st.pyplot(fig2)
        plt.close(fig2)

    with R:
        st.subheader("Prediction")
        sel = st.session_state.selected_sample
        st.caption(f"Currently viewing: **{st.session_state.sample_ids[sel]}**")

        if st.session_state.predictions is not None:
            dfp = st.session_state.predictions
            row = dfp.iloc[sel]
            mode_tag = " (Synthetic Demo)" if predictor.is_synthetic_demo else ""

            st.markdown(f"""
            <div class="pred-card density">
                <div class="label">Density at 20 °C{mode_tag}</div>
                <div class="value">{row['Density (g/cm³)']:.4f}</div>
                <div class="unit">g/cm³</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="pred-card pp">
                <div class="label">Pour Point (PP){mode_tag}</div>
                <div class="value">{row['PP (°C)']:.1f}</div>
                <div class="unit">&deg;C</div>
            </div>
            """, unsafe_allow_html=True)

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Density — Batch Mean", f"{dfp['Density (g/cm³)'].mean():.4f} g/cm³")
            with c2:
                st.metric("PP — Batch Mean", f"{dfp['PP (°C)'].mean():.1f} °C")

            st.divider()
            st.markdown("**All Predictions**")
            st.dataframe(dfp, use_container_width=True, hide_index=True, height=min(300, 35 * len(dfp) + 38))
            st.download_button(
                label="Download Predictions (CSV)",
                data=dfp.to_csv(index=False),
                file_name="mir_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.markdown(
                '<div class="info-panel"><p>Prediction models not found. Run '
                '<code>python demo_data/build_demo_models.py</code> (for synthetic demo) '
                'or <code>python gui_app/deploy_models.py</code> (for user-trained models).</p></div>',
                unsafe_allow_html=True,
            )

    if st.session_state.features is not None:
        st.divider()
        with st.expander("Extracted Spectral Descriptors (50 dimensions)"):
            df_feat = pd.DataFrame(
                st.session_state.features,
                index=st.session_state.sample_ids,
                columns=get_feature_names(),
            )
            st.dataframe(df_feat.style.format("{:.4f}"), use_container_width=True, height=250)
            st.download_button(
                label="Download Features (CSV)",
                data=df_feat.reset_index().rename(columns={"index": "Sample"}).to_csv(index=False),
                file_name="mir_features.csv",
                mime="text/csv",
            )

        with st.expander("End-to-End SHAP Feature Attribution (Selected Sample)"):
            sel = st.session_state.selected_sample
            if st.button("Compute SHAP Attribution for Selected Sample", key="btn_shap"):
                with st.spinner("Computing end-to-end stacking SHAP values ..."):
                    feat_vec = st.session_state.features[sel]
                    shap_d = predictor.compute_shap_for_sample(feat_vec, target="density", max_evals=160)
                    shap_p = predictor.compute_shap_for_sample(feat_vec, target="PP", max_evals=160)
                    st.session_state.shap_cache[sel] = (shap_d, shap_p)

            if sel in st.session_state.shap_cache:
                shap_d, shap_p = st.session_state.shap_cache[sel]
                sc1, sc2 = st.columns(2)
                with sc1:
                    fd = plot_shap_bars(shap_d, "Density (Stacking-GPR)", "g/cm³")
                    st.pyplot(fd)
                    plt.close(fd)
                with sc2:
                    fp = plot_shap_bars(shap_p, "Pour Point (Stacking-MLP)", "°C")
                    st.pyplot(fp)
                    plt.close(fp)

    st.divider()
    mode_footer = "SYNTHETIC DEMO WEIGHTS" if (ready and predictor.is_synthetic_demo) else "USER-DEPLOYED WEIGHTS"
    st.caption(
        f"MIR Spectral Prediction System  |  Mode: {mode_footer}  |  "
        "Stacking: 10 Level-1 base learners + GPR (Density) / MLP (Pour Point)  |  "
        "Features: 50 (25 intensities + 25 areas)"
    )


if __name__ == "__main__":
    main()
