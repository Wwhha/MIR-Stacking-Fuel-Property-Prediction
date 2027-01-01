"""Feature extraction module for the MIR Spectral Prediction GUI.

Delegates preprocessing and 50-dimensional MIR descriptor extraction directly
to `process_scripts/data_process.py` so GUI inference is 100% consistent with
the manuscript training pipeline:
  - Second-order polynomial baseline correction (degree=2)
  - Savitzky-Golay smoothing (window_length=5, polyorder=2)
  - Linear interpolation across 1800-2500 cm-1
  - SNV normalization + zero shifting
  - Peak detection (height=0.1, excluding [1800, 2500] cm-1)
  - Unique nearest-reference matching with non-overlapping half-gap tolerance caps
  - Half-prominence integration windows strictly clipped outside [1800, 2500] cm-1
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from process_scripts.data_process import (
    EXCLUDE_REGION_DEFAULT,
    REFERENCE_WAVENUMBERS as _CANONICAL_REFS,
    extract_reference_peak_features,
    get_reference_feature_names,
    preprocess_spectra as _canonical_preprocess_spectra,
)

REFERENCE_WAVENUMBERS = np.array(_CANONICAL_REFS, dtype=float)

SMOOTH_WINDOW_LENGTH = 5
SMOOTH_POLYORDER = 2
BASELINE_DEGREE = 2
FLATTEN_START = EXCLUDE_REGION_DEFAULT[0]
FLATTEN_END = EXCLUDE_REGION_DEFAULT[1]
PEAK_HEIGHT_THRESHOLD = 0.1
AREA_MATCH_TOLERANCE = 15.0


def preprocess_spectra(
    data: np.ndarray,
    wavelengths: np.ndarray,
    window_length: int = SMOOTH_WINDOW_LENGTH,
    polyorder: int = SMOOTH_POLYORDER,
    baseline_degree: int = BASELINE_DEGREE,
) -> np.ndarray:
    """Apply the canonical manuscript preprocessing pipeline."""
    return _canonical_preprocess_spectra(
        data=data,
        wavelength=wavelengths,
        window_length=window_length,
        polyorder=polyorder,
        baseline_degree=baseline_degree,
        flatten_range=(FLATTEN_START, FLATTEN_END),
    )


def extract_features(
    single_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    ref_wavenumbers: np.ndarray = REFERENCE_WAVENUMBERS,
) -> np.ndarray:
    """Extract the canonical 50-dimensional feature vector from one preprocessed spectrum."""
    feat_df, _ = extract_reference_peak_features(
        prep_data=np.asarray(single_spectrum, dtype=float).reshape(1, -1),
        wavelength=np.asarray(wavelengths, dtype=float),
        ref_wavenumbers=ref_wavenumbers,
        height=PEAK_HEIGHT_THRESHOLD,
        max_tolerance=AREA_MATCH_TOLERANCE,
        exclude_region=(FLATTEN_START, FLATTEN_END),
    )
    return feat_df.iloc[0].to_numpy(dtype=float)


def extract_features_batch(
    preprocessed_data: np.ndarray,
    wavelengths: np.ndarray,
    ref_wavenumbers: np.ndarray = REFERENCE_WAVENUMBERS,
) -> np.ndarray:
    """Extract canonical 50-dimensional feature vectors for a batch of spectra."""
    feat_df, _ = extract_reference_peak_features(
        prep_data=np.asarray(preprocessed_data, dtype=float),
        wavelength=np.asarray(wavelengths, dtype=float),
        ref_wavenumbers=ref_wavenumbers,
        height=PEAK_HEIGHT_THRESHOLD,
        max_tolerance=AREA_MATCH_TOLERANCE,
        exclude_region=(FLATTEN_START, FLATTEN_END),
    )
    return feat_df.to_numpy(dtype=float)


def get_feature_names() -> List[str]:
    """Return the canonical 50 feature names."""
    return get_reference_feature_names(REFERENCE_WAVENUMBERS)


def parse_spectra_input(
    data: np.ndarray,
    wavelengths: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Parse uploaded spectral arrays into (spectra, wavelengths, sample_ids)."""
    has_sample_names = False
    sample_names_from_data: List[str] = []

    try:
        first_col = data[1:, 0] if data.shape[0] > 1 else data[:, 0]
        float(first_col[0])
    except (ValueError, TypeError):
        has_sample_names = True
        sample_names_from_data = [str(x) for x in data[1:, 0]]
        data = data[:, 1:]

    if wavelengths is not None:
        spectra = data.astype(float)
        wavelengths = np.asarray(wavelengths, dtype=float)
        sample_ids = (
            sample_names_from_data
            if has_sample_names
            else [f"Sample_{i + 1:03d}" for i in range(spectra.shape[0])]
        )
        return spectra, wavelengths, sample_ids

    try:
        first_row = data[0, :].astype(float)
    except (ValueError, TypeError):
        first_row = data[1, :].astype(float)
        data = data[1:, :]

    if np.min(first_row) >= 350 and np.max(first_row) <= 4500:
        wavelengths = first_row
        spectra = data[1:, :].astype(float)
    else:
        spectra = data.astype(float)
        wavelengths = np.arange(spectra.shape[1], dtype=float)

    sample_ids = (
        sample_names_from_data
        if has_sample_names
        else [f"Sample_{i + 1:03d}" for i in range(spectra.shape[0])]
    )
    return spectra, wavelengths, sample_ids
