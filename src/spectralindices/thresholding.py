"""
This module contains the functions to threshold the spectral indices

Joel Nicolow, Coastal Research Collaborative, School of Ocean and Earth Science and Technology (2026)
"""

from typing import Callable, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from skimage.measure import find_contours

# (mask, threshold) — True = land for water-bright indices (index <= t).
ThresholdFn = Callable[..., Tuple[np.ndarray, float]]

# Register new techniques here (or call register_threshold). Notebook 02
# iterates this dict, so a new method is one function + one line.
THRESHOLD_METHODS: dict[str, ThresholdFn] = {}


def register_threshold(name: str, fn: ThresholdFn | None = None):
    """Add ``fn`` under ``name``. Use as ``@register_threshold(\"OTSU\")`` or a call."""

    def _deco(func: ThresholdFn) -> ThresholdFn:
        THRESHOLD_METHODS[name] = func
        return func

    if fn is not None:
        return _deco(fn)
    return _deco


def apply_threshold(
    name: str,
    index_2d: np.ndarray,
    **kwargs,
) -> Tuple[np.ndarray, float]:
    if name not in THRESHOLD_METHODS:
        known = ", ".join(THRESHOLD_METHODS) or "(none)"
        raise KeyError(f"Unknown threshold method {name!r}. Registered: {known}")
    return THRESHOLD_METHODS[name](index_2d, **kwargs)


def _clean_index(index_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite-filled 2D array plus 1D values used to choose the threshold."""
    x = np.asarray(index_2d, dtype=np.float64)
    med = np.nanmedian(x)
    x = np.nan_to_num(x, nan=med, posinf=med, neginf=med)
    vals = x[np.isfinite(x)]
    return x, vals


def _otsu_threshold(vals: np.ndarray) -> float:
    if vals.size < 16 or np.unique(vals).size < 2:
        return float(np.median(vals)) if vals.size else 0.0
    try:
        return float(threshold_otsu(vals))
    except ValueError:
        return float(np.median(vals))


def _histogram_local_max_bins(
    hist: np.ndarray,
    prominence_fraction: float,
) -> np.ndarray:
    """Bin indices of histogram local maxima, including range-end modes."""
    if hist.size < 3 or float(np.max(hist)) <= 0:
        return np.array([], dtype=int)
    prom = max(float(np.max(hist)) * float(prominence_fraction), 1e-12)
    peaks, _ = find_peaks(hist, prominence=prom)
    peak_idx = set(int(i) for i in peaks)
    if hist[0] >= hist[1]:
        peak_idx.add(0)
    if hist[-1] >= hist[-2]:
        peak_idx.add(int(hist.size - 1))
    return np.array(sorted(peak_idx), dtype=int)


def _otsu_peak_bracket(
    vals: np.ndarray,
    t_otsu: float,
    *,
    n_bins: int,
    prominence_fraction: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Histogram plus nearest local-max bins ``i1``, ``i2`` with
    ``bin_centers[i1] ≤ t_otsu ≤ bin_centers[i2]``.
    """
    hist, bin_edges = np.histogram(vals, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    peak_idx = _histogram_local_max_bins(hist, prominence_fraction)
    if peak_idx.size < 2:
        return None
    left = peak_idx[bin_centers[peak_idx] <= t_otsu]
    right = peak_idx[bin_centers[peak_idx] >= t_otsu]
    if left.size == 0 or right.size == 0:
        return None
    i1, i2 = int(left[-1]), int(right[0])
    if i2 < i1:
        return None
    return hist, bin_centers, i1, i2


def _iso_contour_length(index_2d: np.ndarray, level: float) -> float:
    """Total Euclidean length (pixel units) of Marching Squares iso-contours."""
    lo, hi = float(np.min(index_2d)), float(np.max(index_2d))
    if not (lo < level < hi):
        return 0.0
    total = 0.0
    for contour in find_contours(index_2d, float(level)):
        if contour is None or len(contour) < 2:
            continue
        d = np.diff(np.asarray(contour, dtype=np.float64), axis=0)
        total += float(np.hypot(d[:, 0], d[:, 1]).sum())
    return total


@register_threshold("OTSU")
def otsu_mask(index_2d: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return (binary_mask, threshold). True = land (index <= threshold) for water-bright indices."""
    x, vals = _clean_index(index_2d)
    t = _otsu_threshold(vals)
    return x <= t, t


@register_threshold("LMIN")
def local_minimum_mask(
    index_2d: np.ndarray,
    *,
    n_bins: int = 256,
    prominence_fraction: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """
    Local-minimum histogram threshold (Shoreliner / Bergsma et al. 2024).

    After Otsu's ``t_otsu``, find histogram local maxima on either side to form
    ``[t1, t2]`` with ``t1 ≤ t_otsu ≤ t2``. The threshold is the histogram
    **argmin** in that interval — the valley between the two modes, closer to
    the instantaneous waterline than Otsu when the classes are unbalanced.

    Falls back to Otsu if the histogram is not bimodal enough to bracket
    ``t_otsu`` with two peaks.

    Reference: Bergsma et al., *Remote Sens.* 2024, 16, 2795 (doi:10.3390/rs16152795).
    """
    x, vals = _clean_index(index_2d)
    t_otsu = _otsu_threshold(vals)
    if vals.size < 16 or np.unique(vals).size < 2:
        return x <= t_otsu, t_otsu

    bracket = _otsu_peak_bracket(
        vals, t_otsu, n_bins=n_bins, prominence_fraction=prominence_fraction
    )
    if bracket is None:
        return x <= t_otsu, t_otsu

    hist, bin_centers, i1, i2 = bracket
    t_min = float(bin_centers[i1 + int(np.argmin(hist[i1 : i2 + 1]))])
    return x <= t_min, t_min


@register_threshold("MSV")
def msv_mask(
    index_2d: np.ndarray,
    *,
    n_bins: int = 256,
    n_thresholds: int = 100,
    prominence_fraction: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """
    Minimum Shoreline Variability threshold (Almar et al. 2012; Graffin et al. 2025).

    After Otsu, take histogram local maxima ``t1 ≤ t_otsu ≤ t2``. Sample
    ``n_thresholds`` (default 100) values linearly between those peaks. For each
    ``t_i`` extract the iso-contour (Marching Squares) and measure its length
    ``L_i``. Relative length change is

        R_i = |L_{i+1} − L_i| / L_i

    The threshold is ``t_MSV = argmin_i R_i`` — the most spatially stable
    waterline in that intensity range. Falls back to Otsu if peaks cannot
    bracket Otsu or all contours are empty.

    References
    ----------
    Almar et al., *J. Coast. Res.* 2012, 28, 1040–1048.
    Graffin et al., *Remote Sens. Environ.* 2025 (satellite adaptation).
    """
    x, vals = _clean_index(index_2d)
    t_otsu = _otsu_threshold(vals)
    if vals.size < 16 or np.unique(vals).size < 2 or n_thresholds < 2:
        return x <= t_otsu, t_otsu

    bracket = _otsu_peak_bracket(
        vals, t_otsu, n_bins=n_bins, prominence_fraction=prominence_fraction
    )
    if bracket is None:
        return x <= t_otsu, t_otsu

    _, bin_centers, i1, i2 = bracket
    t1, t2 = float(bin_centers[i1]), float(bin_centers[i2])
    if not (t2 > t1):
        return x <= t_otsu, t_otsu

    thresholds = np.linspace(t1, t2, int(n_thresholds))
    lengths = np.array(
        [_iso_contour_length(x, t) for t in thresholds], dtype=np.float64
    )
    r = np.full(thresholds.size - 1, np.inf, dtype=np.float64)
    valid = lengths[:-1] > 0
    r[valid] = np.abs(lengths[1:][valid] - lengths[:-1][valid]) / lengths[:-1][valid]
    if not np.isfinite(r).any():
        return x <= t_otsu, t_otsu

    t_msv = float(thresholds[int(np.argmin(r))])
    return x <= t_msv, t_msv


@register_threshold("WPEAKS")
def weighted_peaks_mask(
    index_2d: np.ndarray,
    exclude_mask: Optional[np.ndarray] = None,
    *,
    n_bins: int = 100,
    prominence_fraction: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """
    Histogram-based threshold using **two dominant peaks** (bimodal intuition).

    **Algorithm (short):** Build a 1D histogram of index values. Find local maxima ("peaks") in
    that histogram. Take the **two peaks with the largest counts** (tallest on the curve). Each
    peak has a position along the index axis (``bin_centers``) and a strength (histogram height).
    The threshold ``t`` is the **height-weighted average** of those two positions—i.e. a
    compromise **between** the land cluster and the water cluster, pulled toward whichever peak
    has more pixels.

    **Returns (tuple of two things, same as :func:`otsu_mask`):**

    1. ``mask`` — bool array, same shape as ``index_2d``.
       - ``mask == True``  where ``index_2d <= threshold`` (for NDWI/MNDWI-style indices where
         water is **brighter**, interpret **True ≈ land**, **False ≈ water**).
       - ``mask == False`` where ``index_2d > threshold``.

    2. ``threshold`` — float ``t`` used in that comparison (log it, compare across dates, etc.).

    **When returns are fallbacks:** If there are too few pixels, only one distinct value, fewer
    than two peaks after filtering, or zero total peak weight, we set ``t`` to ``median(vals)``
    and still return ``(x <= t, t)`` so callers always get a mask and a scalar.

    Parameters
    ----------
    index_2d
        2D spectral index (e.g. NDWI or MNDWI).
    exclude_mask
        Optional boolean array, same shape as ``index_2d``. **True** = pixel **excluded** from the
        histogram only; the final ``mask`` still thresholds **every** pixel of ``index_2d``.
    n_bins
        Number of histogram bins for peak search.
    prominence_fraction
        Peaks must rise by at least ``max(hist) * prominence_fraction`` above their surroundings
        (passed to :func:`scipy.signal.find_peaks` as ``prominence``).
    """
    # --- 1) Clean 2D index (same preprocessing idea as otsu_mask) ---
    # float64 for stable sums; replace NaN/inf so every pixel can be compared to t at the end.
    x = np.asarray(index_2d, dtype=np.float64)
    med = np.nanmedian(x)
    x = np.nan_to_num(x, nan=med, posinf=med, neginf=med)

    # --- 2) 1D sample used only to build the histogram (votes for peaks) ---
    if exclude_mask is not None:
        ex = np.asarray(exclude_mask, dtype=bool)
        if ex.shape != x.shape:
            raise ValueError(
                f"exclude_mask shape {ex.shape} must match index_2d shape {x.shape}"
            )
        vals = x[~ex].ravel()
    else:
        # Use every pixel for the histogram (no spatial mask).
        vals = x.ravel()

    if vals.size == 0:
        # Cannot build a histogram or a threshold.
        raise ValueError("No valid pixels for weighted peaks thresholding")

    # Too little variation for two peaks — split at median instead.
    # Returns: (land_mask, t) with land_mask = (x <= t), t = median(vals).
    if vals.size < 16 or np.unique(vals).size < 2:
        t = float(np.median(vals))
        return x <= t, t

    # --- 3) Histogram: count how many pixels fall in each index-value bin ---
    hist, bin_edges = np.histogram(vals, bins=n_bins)
    # Midpoint of each bin in *index units* (NDWI/MNDWI scale), not bin index.
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    # --- 4) Local maxima on the histogram "curve" (counts vs bin index) ---
    # prominence drops spurious tiny bumps; scale is tied to the tallest bin.
    prom = max(float(np.max(hist)) * float(prominence_fraction), 1e-12)
    peaks, _ = find_peaks(hist, prominence=prom)

    # Not bimodal enough for two peaks — same median fallback and return shape.
    if peaks.size < 2:
        t = float(np.median(vals))
        return x <= t, t

    # --- 5) Two strongest peaks by *histogram height* (pixel count at that mode) ---
    peak_heights = hist[peaks]
    order = np.argsort(peak_heights)
    two = peaks[order[-2:]]  # indices along the histogram axis (which bin each peak sits in)
    two = np.sort(two)  # order peaks left-to-right along increasing index values

    p1_i, p2_i = int(two[0]), int(two[1])
    h1, h2 = float(hist[p1_i]), float(hist[p2_i])  # weights: how many pixels near each mode
    v1, v2 = float(bin_centers[p1_i]), float(bin_centers[p2_i])  # index values at those modes
    total = h1 + h2
    if total <= 0:
        t = float(np.median(vals))
        return x <= t, t

    # --- 6) Single scalar threshold between the two modes ---
    # Weighted mean in index space: more pixels => pull t closer to that peak's v.
    t = (v1 * h1 + v2 * h2) / total

    # --- 7) Classify full 2D image (every pixel) with that t ---
    # Return tuple: (binary_land_mask, threshold_used).
    return x <= t, t
