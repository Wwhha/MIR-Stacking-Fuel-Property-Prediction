"""Spectral preprocessing and chemically aligned MIR feature extraction.

Implements the canonical preprocessing pipeline reported in the manuscript:
  1. Second-order polynomial baseline correction
  2. Savitzky-Golay smoothing (window_length=5, polyorder=2)
  3. Linear interpolation across the diamond ATR / atmospheric CO2 region (1800-2500 cm-1)
  4. Standard Normal Variate (SNV) normalization
  5. Zero shifting to a non-negative intensity scale

Feature extraction guarantees:
  - Unique nearest-reference peak assignment with non-overlapping half-gap
    tolerance caps (`min(15.0, 0.5 * min_neighbor_gap)`), preventing duplicate
    peak allocation across closely spaced bands (e.g., 1365 vs. 1376 cm-1).
  - Explicit exclusion of peaks inside [1800, 2500] cm-1 and strict clipping of
    every peak's half-prominence integration window outside [1800, 2500] cm-1.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.signal import find_peaks, peak_widths, savgol_filter
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

REFERENCE_WAVENUMBERS: List[float] = [
    720.0, 911.0, 937.0, 964.0, 1118.0, 1169.0, 1197.0, 1245.0, 1316.0, 1342.0,
    1365.0, 1376.0, 1399.0, 1437.0, 1460.0, 1501.0, 1624.0, 1743.0, 1792.0,
    2677.0, 2748.0, 2855.0, 2871.0, 2955.0, 3018.0,
]

EXCLUDE_REGION_DEFAULT: Tuple[float, float] = (1800.0, 2500.0)


def get_reference_feature_names(
    ref_wavenumbers: Sequence[float] = REFERENCE_WAVENUMBERS,
) -> List[str]:
    """Return the canonical 50 descriptor column names (25 intensities + 25 areas)."""
    intensity_cols = [f"{int(round(w))}" for w in ref_wavenumbers]
    area_cols = [f"{int(round(w))} Area" for w in ref_wavenumbers]
    return intensity_cols + area_cols


def compute_effective_tolerances(
    ref_wavenumbers: Sequence[float] = REFERENCE_WAVENUMBERS,
    max_tolerance: float = 15.0,
) -> np.ndarray:
    """Compute non-overlapping half-gap matching tolerance per reference peak."""
    refs = np.asarray(ref_wavenumbers, dtype=float)
    order = np.argsort(refs)
    sorted_refs = refs[order]
    eff_sorted = np.full(len(refs), float(max_tolerance), dtype=float)
    for i in range(len(sorted_refs)):
        gaps: List[float] = []
        if i > 0:
            gaps.append(float(sorted_refs[i] - sorted_refs[i - 1]))
        if i < len(sorted_refs) - 1:
            gaps.append(float(sorted_refs[i + 1] - sorted_refs[i]))
        if gaps:
            eff_sorted[i] = min(float(max_tolerance), 0.5 * min(gaps))
    eff_tol = np.empty_like(eff_sorted)
    eff_tol[order] = eff_sorted
    return eff_tol


def baseline_correction(spectra: np.ndarray, degree: int = 2) -> np.ndarray:
    """Subtract a least-squares polynomial baseline from each spectrum."""
    spectra = np.asarray(spectra, dtype=float)
    corrected = np.zeros_like(spectra, dtype=float)
    x = np.arange(spectra.shape[1], dtype=float).reshape(-1, 1)
    X_poly = PolynomialFeatures(degree).fit_transform(x)
    model = LinearRegression()
    for i in range(spectra.shape[0]):
        y = spectra[i, :]
        model.fit(X_poly, y)
        corrected[i, :] = y - model.predict(X_poly)
    return corrected


def smooth_spectra(
    spectra: np.ndarray,
    window_length: int = 5,
    polyorder: int = 2,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing along the wavenumber axis."""
    spectra = np.asarray(spectra, dtype=float)
    return savgol_filter(spectra, window_length=window_length, polyorder=polyorder, axis=1)


def flatten_region(
    spectra: np.ndarray,
    wavelength: np.ndarray,
    start: float = 1800.0,
    end: float = 2500.0,
) -> np.ndarray:
    """Replace spectra within [start, end] cm-1 with linear interpolation between endpoints."""
    wavelength = np.asarray(wavelength, dtype=float)
    flattened = np.asarray(spectra, dtype=float).copy()
    mask = (wavelength >= start) & (wavelength <= end)
    if not np.any(mask):
        return flattened
    n_pts = int(mask.sum())
    for i in range(flattened.shape[0]):
        seg = flattened[i, mask]
        flattened[i, mask] = np.linspace(seg[0], seg[-1], n_pts)
    return flattened


def snv_transform(spectra: np.ndarray) -> np.ndarray:
    """Standard Normal Variate (SNV) row-wise normalization."""
    spectra = np.asarray(spectra, dtype=float)
    mean = np.mean(spectra, axis=1, keepdims=True)
    std = np.std(spectra, axis=1, keepdims=True)
    std = np.where(std == 0.0, 1.0, std)
    return (spectra - mean) / std


def preprocess_spectra(
    data: np.ndarray,
    wavelength: np.ndarray,
    window_length: int = 5,
    polyorder: int = 2,
    baseline_degree: int = 2,
    flatten_range: Optional[Tuple[float, float]] = EXCLUDE_REGION_DEFAULT,
) -> np.ndarray:
    """Canonical manuscript preprocessing pipeline."""
    wavelength = np.asarray(wavelength, dtype=float)
    arr = np.asarray(data, dtype=float)
    bc = baseline_correction(arr, degree=baseline_degree)
    sm = smooth_spectra(bc, window_length=window_length, polyorder=polyorder)
    if flatten_range is not None:
        sm = flatten_region(sm, wavelength, flatten_range[0], flatten_range[1])
    snv = snv_transform(sm)
    snv -= np.min(snv, axis=1, keepdims=True)
    return snv


def preprocess_spectra_masked(
    data: np.ndarray,
    wavelength: np.ndarray,
    window_length: int = 5,
    polyorder: int = 2,
    baseline_degree: int = 2,
    exclude_region: Tuple[float, float] = EXCLUDE_REGION_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sensitivity-audit preprocessing: excludes [1800, 2500] cm-1 prior to SNV."""
    wavelength = np.asarray(wavelength, dtype=float)
    arr = np.asarray(data, dtype=float)
    mask_keep = ~((wavelength >= exclude_region[0]) & (wavelength <= exclude_region[1]))

    bc = np.zeros_like(arr, dtype=float)
    x_all = np.arange(len(wavelength), dtype=float).reshape(-1, 1)
    poly = PolynomialFeatures(baseline_degree)
    X_all = poly.fit_transform(x_all)
    X_keep = X_all[mask_keep]
    model = LinearRegression()
    for i in range(arr.shape[0]):
        model.fit(X_keep, arr[i, mask_keep])
        bc[i, :] = arr[i, :] - model.predict(X_all)

    low_mask = wavelength < exclude_region[0]
    high_mask = wavelength > exclude_region[1]
    sm_low = smooth_spectra(bc[:, low_mask], window_length=window_length, polyorder=polyorder)
    sm_high = smooth_spectra(bc[:, high_mask], window_length=window_length, polyorder=polyorder)

    sm_kept = np.empty((arr.shape[0], int(mask_keep.sum())), dtype=float)
    wl_kept = wavelength[mask_keep]
    sm_kept[:, wl_kept < exclude_region[0]] = sm_low
    sm_kept[:, wl_kept > exclude_region[1]] = sm_high

    snv = snv_transform(sm_kept)
    snv -= np.min(snv, axis=1, keepdims=True)
    return snv, wl_kept


def _clipped_peak_area(
    spectrum: np.ndarray,
    wavelength: np.ndarray,
    left_raw: int,
    right_raw: int,
    peak_wn: float,
    exclude_region: Optional[Tuple[float, float]] = EXCLUDE_REGION_DEFAULT,
) -> Tuple[float, float, float, bool]:
    """Integrate absorbance over half-prominence window clipped outside exclude_region."""
    n_wl = len(wavelength)
    lo = max(0, min(left_raw, right_raw))
    hi = min(n_wl - 1, max(left_raw, right_raw))
    if hi <= lo:
        w = float(wavelength[lo])
        return 0.0, w, w, False

    idx = np.arange(lo, hi + 1)
    w_seg = wavelength[idx]
    y_seg = spectrum[idx]
    was_clipped = False

    if exclude_region is not None:
        ex_lo, ex_hi = exclude_region
        if peak_wn < ex_lo:
            keep = w_seg < ex_lo
        elif peak_wn > ex_hi:
            keep = w_seg > ex_hi
        else:
            keep = np.zeros_like(w_seg, dtype=bool)
        if not np.all(keep):
            was_clipped = True
        w_seg = w_seg[keep]
        y_seg = y_seg[keep]

    if len(w_seg) < 2:
        return 0.0, float(peak_wn), float(peak_wn), was_clipped

    if w_seg[0] > w_seg[-1]:
        w_seg = w_seg[::-1]
        y_seg = y_seg[::-1]

    area = float(abs(simpson(y=y_seg, x=w_seg)))
    return area, float(w_seg[0]), float(w_seg[-1]), was_clipped


def extract_reference_peak_features(
    prep_data: np.ndarray,
    wavelength: np.ndarray,
    ref_wavenumbers: Sequence[float] = REFERENCE_WAVENUMBERS,
    height: float = 0.1,
    max_tolerance: float = 15.0,
    exclude_region: Optional[Tuple[float, float]] = EXCLUDE_REGION_DEFAULT,
    sample_ids: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract 50 aligned MIR peak-intensity and peak-area descriptors with audit trail.

    Guarantees:
      1. No detected peak inside `exclude_region` is used.
      2. Each detected peak is uniquely assigned to at most one nearest reference wavenumber
         within `min(max_tolerance, 0.5 * min_neighbor_gap)`.
      3. Integration windows are strictly clipped outside `exclude_region`.
      4. Integrated areas are non-negative regardless of wavenumber ordering.
    """
    prep_data = np.asarray(prep_data, dtype=float)
    wavelength = np.asarray(wavelength, dtype=float)
    refs = np.asarray(ref_wavenumbers, dtype=float)
    eff_tol = compute_effective_tolerances(refs, max_tolerance=max_tolerance)
    n_samples = prep_data.shape[0]
    n_refs = len(refs)

    if sample_ids is None:
        sample_ids = [f"Sample_{i + 1:03d}" for i in range(n_samples)]

    intensities = np.zeros((n_samples, n_refs), dtype=float)
    areas = np.zeros((n_samples, n_refs), dtype=float)
    audit_rows: List[Dict[str, object]] = []

    for i in range(n_samples):
        y = prep_data[i, :].astype(float)
        peaks, _ = find_peaks(y, height=height)
        if exclude_region is not None and len(peaks) > 0:
            ex_lo, ex_hi = exclude_region
            pws_all = wavelength[peaks]
            keep_pk = (pws_all < ex_lo) | (pws_all > ex_hi)
            peaks = peaks[keep_pk]

        if len(peaks) == 0:
            continue

        widths_res = peak_widths(y, peaks, rel_height=0.5)
        peak_wns = wavelength[peaks]

        best_for_ref: Dict[int, Tuple[float, float, int, int]] = {}
        for j, pk in enumerate(peaks):
            pw = float(peak_wns[j])
            dists = np.abs(refs - pw)
            k_star = int(np.argmin(dists))
            dist_star = float(dists[k_star])
            if dist_star <= eff_tol[k_star]:
                cand = (dist_star, -float(y[pk]), j, int(pk))
                if k_star not in best_for_ref or cand < best_for_ref[k_star]:
                    best_for_ref[k_star] = cand

        for k_star, (dist_star, _neg_h, j, pk) in best_for_ref.items():
            pw = float(wavelength[pk])
            intensities[i, k_star] = float(y[pk])

            left_raw = int(widths_res[2][j])
            right_raw = int(widths_res[3][j])
            raw_lo_i = max(0, min(left_raw, right_raw))
            raw_hi_i = min(len(wavelength) - 1, max(left_raw, right_raw))
            raw_w_lo = float(min(wavelength[raw_lo_i], wavelength[raw_hi_i]))
            raw_w_hi = float(max(wavelength[raw_lo_i], wavelength[raw_hi_i]))
            raw_overlaps = False
            if exclude_region is not None:
                raw_overlaps = not (raw_w_hi < exclude_region[0] or raw_w_lo > exclude_region[1])

            area, clip_w_lo, clip_w_hi, was_clipped = _clipped_peak_area(
                y, wavelength, left_raw, right_raw, pw, exclude_region=exclude_region
            )
            areas[i, k_star] = area

            clipped_overlaps = False
            if exclude_region is not None:
                clipped_overlaps = not (clip_w_hi < exclude_region[0] or clip_w_lo > exclude_region[1])

            audit_rows.append({
                "sample_idx": i,
                "sample_id": sample_ids[i],
                "ref_wavenumber": float(refs[k_star]),
                "eff_tolerance": float(eff_tol[k_star]),
                "matched_wavenumber": pw,
                "delta_wn": dist_star,
                "peak_intensity": float(y[pk]),
                "peak_area": area,
                "raw_bound_lo": raw_w_lo,
                "raw_bound_hi": raw_w_hi,
                "raw_overlaps_exclude": raw_overlaps,
                "clipped_bound_lo": clip_w_lo,
                "clipped_bound_hi": clip_w_hi,
                "was_clipped": was_clipped,
                "clipped_overlaps_exclude": clipped_overlaps,
            })

    cols = get_reference_feature_names(refs)
    feat_df = pd.DataFrame(np.hstack([intensities, areas]), columns=cols)
    audit_df = pd.DataFrame(audit_rows)
    return feat_df, audit_df


def extract_single_spectrum_features(
    spectrum: np.ndarray,
    wavelength: np.ndarray,
    ref_wavenumbers: Sequence[float] = REFERENCE_WAVENUMBERS,
    height: float = 0.1,
    max_tolerance: float = 15.0,
    exclude_region: Optional[Tuple[float, float]] = EXCLUDE_REGION_DEFAULT,
) -> np.ndarray:
    """Convenience wrapper for single-spectrum GUI inference."""
    feat_df, _ = extract_reference_peak_features(
        prep_data=np.asarray(spectrum, dtype=float).reshape(1, -1),
        wavelength=np.asarray(wavelength, dtype=float),
        ref_wavenumbers=ref_wavenumbers,
        height=height,
        max_tolerance=max_tolerance,
        exclude_region=exclude_region,
    )
    return feat_df.iloc[0].to_numpy(dtype=float)
