"""Intersect extracted shorelines with site transects."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point
from tqdm import tqdm

from src.acquisition import timestamp_for_tiff
from src.geospatial import (
    convert_pix2world,
    get_georef,
    landsat_collection2_qa_pixel_usable,
    load_transects_for_tiff,
    read_band_by_name,
)
from src.shoreline import (
    extract_contours_raw,
    morpho_clean_udm_usable_mask,
    process_extracted_contours,
    process_img_classif,
)
from src.sites import (
    SITENAMES,
    load_selected_transect_names,
    transects_path,
)


def _contour_to_world_geometry(contour, georef):
    if isinstance(contour, (list, tuple)):
        lines = []
        for c in contour:
            c = np.asarray(c, dtype=float)
            if c.ndim != 2 or len(c) < 2:
                continue
            lines.append(LineString(convert_pix2world(c, georef)))
        if not lines:
            return LineString()
        if len(lines) == 1:
            return lines[0]
        return MultiLineString(lines)
    contour = np.asarray(contour, dtype=float)
    if contour.ndim != 2 or len(contour) < 2:
        return LineString()
    return LineString(convert_pix2world(contour, georef))


def _intersection_points(intersection):
    if intersection is None or intersection.is_empty:
        return []
    geom_type = intersection.geom_type
    if geom_type == "Point":
        return [intersection]
    if geom_type == "MultiPoint":
        return list(intersection.geoms)
    if geom_type in ("LineString", "LinearRing", "MultiLineString"):
        return []
    if geom_type == "GeometryCollection":
        pts = []
        for geom in intersection.geoms:
            pts.extend(_intersection_points(geom))
        return pts
    return []


def get_transect_intersections(
    contour,
    transect_fn,
    tiff_fn: str,
    selected_transect_names: list[str] | None = None,
) -> dict:
    georef = get_georef(tiff_fn)
    contour = _contour_to_world_geometry(contour, georef)
    if isinstance(transect_fn, dict):
        transects = transect_fn
    else:
        transects = load_transects_for_tiff(
            transect_fn, tiff_fn, selected_transect_names=selected_transect_names
        )

    selected_set = (
        {str(n) for n in selected_transect_names} if selected_transect_names is not None else None
    )
    names = []
    distances = []
    for transect in transects["features"]:
        coords = transect["geometry"]["coordinates"]
        if isinstance(coords[0][0], list):
            coords = [pt for segment in coords for pt in segment]
        transect_line = LineString(coords)
        props = transect["properties"]
        transect_name = str(props["name"] if "name" in props else props["GISID"])
        if selected_set is not None and transect_name not in selected_set:
            continue
        names.append(transect_name)
        pts = _intersection_points(transect_line.intersection(contour))
        if len(pts) != 1:
            distances.append(None)
            continue
        distances.append(transect_line.project(Point(pts[0])))
    return {**{"tiff_fn": tiff_fn, "annotator": None}, **dict(zip(names, distances))}


def usable_mask_from_tiff(tiff_fn: str, satname: str, shape) -> np.ndarray:
    udm = read_band_by_name(tiff_fn, "UDM", fallback_index=5)
    if satname == "S2":
        usable = udm == 0
    else:
        usable = landsat_collection2_qa_pixel_usable(udm, strict=False)
    return morpho_clean_udm_usable_mask(
        usable, disk_radius=2, remove_small_unusable=256
    )


def load_pred_mask(fn: str) -> np.ndarray:
    if fn.endswith(".npz"):
        with np.load(fn) as data:
            return np.squeeze(data["pred"])
    return np.squeeze(np.load(fn))


def resolve_scene_tiff(pred_fn: str, sitename: str, satname: str, data_dir="data") -> str:
    stem = Path(pred_fn).name
    for suffix in ("_pred.npz", "_pred.npy"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    prefix = f"{sitename}-"
    scene_id = stem[len(prefix) :] if stem.startswith(prefix) else stem
    pattern = os.path.join(data_dir, "sat_images", sitename, satname, f"{scene_id}.tif")
    matches = glob(pattern)
    if not matches:
        pattern = os.path.join(data_dir, "sat_images", sitename, "**", f"*{scene_id}*.tif")
        matches = sorted(glob(pattern, recursive=True))
        matches = [m for m in matches if "udm" not in os.path.basename(m).lower()]
    if not matches:
        raise FileNotFoundError(f"No scene GeoTIFF for {pred_fn}")
    return matches[0]


def extract_one_mask(
    pred_fn: str,
    *,
    sitename: str,
    satname: str,
    data_dir: str = "data",
    selected_only: bool = True,
    min_usable_fraction: float = 0.95,
) -> dict | None:
    pred = load_pred_mask(pred_fn)
    tiff_fn = resolve_scene_tiff(pred_fn, sitename, satname, data_dir=data_dir)
    usable = usable_mask_from_tiff(tiff_fn, satname, pred.shape)
    if float(np.mean(usable)) < min_usable_fraction:
        return None

    pred_mask = pred >= 0.5
    pred_mask = process_img_classif(pred_mask, min_land_size=500, min_water_size=500)
    pred_mask = process_img_classif(
        pred_mask, min_land_size=100, min_water_size=100, erosion_flag=False, dilation_flag=False
    )
    pred_mask = np.squeeze(pred_mask)

    contours = extract_contours_raw(pred_mask)
    contours = process_extracted_contours(contours, usable)
    contour_segments = [c for c in contours if c is not None and len(c) > 1]
    if not contour_segments:
        return None

    transect_fn = str(transects_path(sitename, data_dir))
    selected = load_selected_transect_names(sitename, data_dir) if selected_only else None
    transects = load_transects_for_tiff(transect_fn, tiff_fn, selected_transect_names=selected)
    intersect = get_transect_intersections(
        contour_segments,
        transects,
        tiff_fn,
        selected_transect_names=selected,
    )
    timestamp = timestamp_for_tiff(tiff_fn, satname=satname)
    row = {
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "tiff_fn": tiff_fn,
        "annotator": None,
    }
    row.update({k: intersect[k] for k in intersect if k not in ("tiff_fn", "annotator")})
    return row


def intersections_csv_path(
    sitename: str,
    approach: str,
    satname: str,
    data_dir: str = "data",
    selected_only: bool = True,
) -> Path:
    suffix = "selected" if selected_only else "all"
    return (
        Path(data_dir)
        / "transect_intersections"
        / sitename
        / f"{approach}_{sitename}_{satname}_{suffix}_transect_intersections.csv"
    )


def run_transect_intersections(
    *,
    sitenames: list[str] | None = None,
    approaches: list[str] | None = None,
    data_dir: str = "data",
    selected_only: bool = True,
    overwrite: bool = False,
) -> list[Path]:
    """
    Convert saved masks to shoreline chainages.

    By default only the study's selected transects are written. Pass
    ``selected_only=False`` to intersect every transect shipped in siteinfo.
    """
    data_dir_p = Path(data_dir)
    mask_root = data_dir_p / "pred_masks"
    if approaches is None:
        approaches = sorted(p.name for p in mask_root.iterdir()) if mask_root.exists() else []
    if sitenames is None:
        sitenames = list(SITENAMES)

    written: list[Path] = []
    for approach in approaches:
        for sitename in sitenames:
            approach_site = mask_root / approach / sitename
            if not approach_site.exists():
                continue
            satnames = sorted(p.name for p in approach_site.iterdir() if p.is_dir())
            for satname in satnames:
                out_csv = intersections_csv_path(
                    sitename, approach, satname, data_dir=data_dir, selected_only=selected_only
                )
                pred_fns = sorted(glob(str(approach_site / satname / "*_pred.npy")))
                pred_fns += sorted(glob(str(approach_site / satname / "*_pred.npz")))
                if not pred_fns:
                    continue

                existing = None
                done = set()
                if out_csv.exists() and not overwrite:
                    existing = pd.read_csv(out_csv)
                    if "tiff_fn" in existing.columns:
                        done = {Path(str(t)).stem for t in existing["tiff_fn"].dropna()}

                rows = []
                for fn in tqdm(pred_fns, desc=f"{approach} {sitename} {satname}"):
                    scene = Path(fn).name.replace("_pred.npy", "").replace("_pred.npz", "")
                    scene = scene[len(sitename) + 1 :] if scene.startswith(f"{sitename}-") else scene
                    if scene in done:
                        continue
                    try:
                        row = extract_one_mask(
                            fn,
                            sitename=sitename,
                            satname=satname,
                            data_dir=data_dir,
                            selected_only=selected_only,
                        )
                    except Exception as exc:  # noqa: BLE001 — keep batch moving
                        print(f"skip {fn}: {exc}")
                        continue
                    if row is not None:
                        rows.append(row)

                if not rows and existing is None:
                    continue
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                df_new = pd.DataFrame(rows)
                if existing is not None and len(existing):
                    df = pd.concat([existing, df_new], ignore_index=True)
                else:
                    df = df_new
                df.to_csv(out_csv, index=False)
                written.append(out_csv)
                print(f"wrote {out_csv} ({len(df)} rows)")
    return written
