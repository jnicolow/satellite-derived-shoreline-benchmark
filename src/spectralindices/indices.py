"""Spectral water indices used in the 20-method shoreline benchmark."""

from __future__ import annotations

from src.geospatial import open_geotiff, select_bands_from_dataset

INDEX_NAMES = ("NDWI", "MNDWI", "AWEI_nsh", "AWEI_sh", "SCoWI")


def compute_indices_from_bands(B, G, R, N, S1, S2, EPS=1e-6):
    ndwi = (G - N) / (G + N + EPS)
    mndwi = (G - S1) / (G + S1 + EPS)
    awei_nsh = 4.0 * (G - S1) - (0.25 * N + 2.75 * S2)
    awei_sh = B + 2.5 * G - 1.5 * (N + S1) - 0.25 * S2
    scowi = B + 2.0 * (G - N) - 0.75 * S1 - 0.5 * S2
    return {
        "NDWI": ndwi,
        "MNDWI": mndwi,
        "AWEI_nsh": awei_nsh,
        "AWEI_sh": awei_sh,
        "SCoWI": scowi,
    }


def compute_indices(tiff_fn, bands=("B", "G", "R", "IR", "SWIR1", "SWIR2"), EPS=1e-6):
    src = open_geotiff(tiff_fn)
    try:
        B, G, R, N, S1, S2 = select_bands_from_dataset(src, bands)
    finally:
        src.close()
    return compute_indices_from_bands(B, G, R, N, S1, S2, EPS)
