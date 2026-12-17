"""Batch spectral-index land/water masks for downloaded scenes."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.sites import SITENAMES
from src.spectralindices.indices import compute_indices
from src.spectralindices.thresholding import THRESHOLD_METHODS


def spectral_approaches() -> list[str]:
    return [f"{index}_{method}" for index in ("NDWI", "MNDWI", "AWEI_nsh", "AWEI_sh", "SCoWI") for method in THRESHOLD_METHODS]


def run_spectral_index_masks(
    sitenames: list[str] | None = None,
    *,
    data_dir: str | Path = "data",
    overwrite: bool = False,
) -> dict[str, int]:
    """
    Write 20 spectral-index masks per scene.

    Masks are stored as ``uint8`` arrays with 1 = land and 0 = water:
    ``data/pred_masks/{index}_{threshold}/{sitename}/{sat}/{sitename}-{scene}_pred.npy``
    """
    data_dir = Path(data_dir)
    sat_root = data_dir / "sat_images"
    mask_root = data_dir / "pred_masks"
    sites = list(sitenames) if sitenames is not None else [
        s for s in (os.listdir(sat_root) if sat_root.exists() else []) if s in SITENAMES
    ]
    counts = {name: 0 for name in spectral_approaches()}

    for sitename in sites:
        tiff_fns = sorted(glob(str(sat_root / sitename / "*" / "*.tif")))
        print(f"{sitename}: {len(tiff_fns)} scenes")
        for tiff_fn in tqdm(tiff_fns, desc=sitename):
            scene = Path(tiff_fn).stem
            satname = Path(tiff_fn).parent.name
            try:
                index_dict = compute_indices(tiff_fn)
            except KeyError as exc:
                print(f"skip {tiff_fn}: {exc}")
                continue

            for index_name, index_2d in index_dict.items():
                short_save = f"{sitename}-{scene}_pred.npy"
                for method, mask_fn in THRESHOLD_METHODS.items():
                    approach = f"{index_name}_{method}"
                    save_dir = mask_root / approach / sitename / satname
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_fn = save_dir / short_save
                    if save_fn.exists() and not overwrite:
                        continue
                    mask, _threshold = mask_fn(index_2d)
                    np.save(save_fn, np.asarray(mask, dtype=np.uint8))
                    counts[approach] += 1
    return counts
