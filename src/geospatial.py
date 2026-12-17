"""Raster and transect geometry helpers for shoreline extraction."""

from __future__ import annotations

import json
import re
from typing import Sequence, Union

import numpy as np
import rasterio
import skimage.transform as transform

try:
    from osgeo import gdal, osr
except ImportError:  # optional; rasterio / pyproj cover the same operations
    gdal = None
    osr = None

_TOKEN_TO_DESC_LABELS = {
    "B": {"B", "BLUE"},
    "BLUE": {"B", "BLUE"},
    "G": {"G", "GREEN"},
    "GREEN": {"G", "GREEN"},
    "R": {"R", "RED"},
    "RED": {"R", "RED"},
    "IR": {"IR", "NIR", "NEARINFRARED"},
    "NIR": {"IR", "NIR", "NEARINFRARED"},
    "SWIR1": {"SWIR1", "S1"},
    "S1": {"SWIR1", "S1"},
    "SWIR2": {"SWIR2", "S2"},
    "S2": {"SWIR2", "S2"},
    "UDM": {"UDM", "QA", "QAPLAYER", "QAPIXEL", "QA_PIXEL", "CLOUD"},
    "QA": {"UDM", "QA", "QAPLAYER", "QAPIXEL", "QA_PIXEL"},
}
_COMPACT_KEYS = tuple(sorted(_TOKEN_TO_DESC_LABELS.keys(), key=lambda k: (len(k), k), reverse=True))


def get_epsg(tiff_path: str) -> str:
    with rasterio.open(tiff_path, "r") as data:
        epsg_str = str(data.crs)
    return epsg_str.split(":")[-1]


def convert_coor_arr_epsg(coord_arr, epsg_old, epsg_new):
    if coord_arr is None:
        return np.zeros((0, 2), dtype=float)
    if len(coord_arr.shape) > 2:
        coord_arr = coord_arr.reshape(-1, coord_arr.shape[-1])
    coord_arr = np.asarray(coord_arr, dtype=float)
    if coord_arr.size == 0:
        return coord_arr

    epsg_old_i = int(epsg_old)
    epsg_new_i = int(epsg_new)
    if epsg_old_i == epsg_new_i:
        return coord_arr

    if osr is not None:
        src = osr.SpatialReference()
        src.ImportFromEPSG(epsg_old_i)
        dst = osr.SpatialReference()
        dst.ImportFromEPSG(epsg_new_i)
        try:
            src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        except AttributeError:
            pass

        tr = osr.CoordinateTransformation(src, dst)
        out = np.empty_like(coord_arr)
        for i in range(coord_arr.shape[0]):
            x, y, _ = tr.TransformPoint(float(coord_arr[i, 0]), float(coord_arr[i, 1]))
            out[i, 0] = x
            out[i, 1] = y
        return out

    from pyproj import Transformer

    transformer = Transformer.from_crs(
        f"EPSG:{epsg_old_i}", f"EPSG:{epsg_new_i}", always_xy=True
    )
    x, y = transformer.transform(coord_arr[:, 0], coord_arr[:, 1])
    return np.column_stack([x, y])


def convert_pix2world(points, georef):
    aff_mat = np.array(
        [[georef[1], georef[2], georef[0]], [georef[4], georef[5], georef[3]], [0, 0, 1]]
    )
    tform = transform.AffineTransform(aff_mat)
    if isinstance(points, list):
        converted = []
        for arr in points:
            converted.append(tform(arr[:, [1, 0]]))
        return converted
    if isinstance(points, np.ndarray):
        return tform(points[:, [1, 0]])
    raise TypeError("points must be a numpy array or list of arrays")


def convert_world2pix(points, georef):
    aff_mat = np.array(
        [[georef[1], georef[2], georef[0]], [georef[4], georef[5], georef[3]], [0, 0, 1]]
    )
    tform = transform.AffineTransform(aff_mat)
    if isinstance(points, list):
        points = np.array(points)
    if isinstance(points, np.ndarray):
        if points.shape[1] == 3:
            points = points[:, :2]
        return tform.inverse(points)
    raise TypeError("points must be a numpy array or list of coordinates")


def get_georef(tif_path: str) -> np.ndarray:
    """Return GDAL geotransform [Xtr, Xscale, Xshear, Ytr, Yshear, Yscale]."""
    if gdal is not None:
        data = gdal.Open(tif_path, gdal.GA_ReadOnly)
        return np.array(data.GetGeoTransform())
    with rasterio.open(tif_path) as src:
        t = src.transform
        return np.array([t.c, t.a, t.b, t.f, t.d, t.e], dtype=float)


def open_geotiff(path: str) -> rasterio.io.DatasetReader:
    src = rasterio.open(path)
    if src.count < 1:
        src.close()
        raise ValueError(f"No bands in raster: {path!r}")
    return src


def _norm_band_name(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _tokenize_compact_band_string(s: str):
    s = _norm_band_name(s)
    out = []
    i = 0
    while i < len(s):
        matched = False
        for key in _COMPACT_KEYS:
            if s.startswith(key, i):
                out.append(key)
                i += len(key)
                matched = True
                break
        if not matched:
            out.append(s[i])
            i += 1
    return out


def _parse_bands_argument(bands: Union[str, Sequence[str]]) -> list[str]:
    if isinstance(bands, (list, tuple)):
        return [str(x).strip() for x in bands if str(x).strip()]
    if isinstance(bands, str):
        text = bands.strip()
        if not text:
            raise ValueError("bands string is empty")
        if (" " in text) or ("," in text):
            parts = re.split(r"[\s,]+", text.replace(",", " "))
            return [p for p in parts if p]
        return list(_tokenize_compact_band_string(text))
    raise TypeError("bands must be str, list, or tuple")


def _band_description_labels(src: rasterio.io.DatasetReader):
    out = []
    for b in range(1, src.count + 1):
        raw = ""
        if src.descriptions is not None and (b - 1) < len(src.descriptions):
            raw = src.descriptions[b - 1] or ""
        label = _norm_band_name(raw) or f"BAND{b}"
        out.append((b, label))
    return out


def select_bands_from_dataset(src, bands, *, dtype=np.float32) -> np.ndarray:
    tokens = _parse_bands_argument(bands)
    desc_list = _band_description_labels(src)
    idxs = []
    for tok in tokens:
        key = _norm_band_name(tok)
        want = _TOKEN_TO_DESC_LABELS.get(key, {key})
        hit = None
        for bidx, label in desc_list:
            if label in want:
                hit = bidx
                break
        if hit is None:
            available = [label for _, label in desc_list]
            raise KeyError(
                f"No band matches prompt {tok!r}. "
                f"Normalized description labels in file (in band order): {available}"
            )
        idxs.append(hit)
    layers = [np.asarray(src.read(i), dtype=dtype) for i in idxs]
    return np.stack(layers, axis=0)


def resolve_band_index(src, band, *, fallback_index: int | None = None) -> int:
    if isinstance(band, int):
        if band < 1 or band > src.count:
            raise ValueError(f"Band index {band} out of range 1..{src.count}")
        return band
    tokens = _parse_bands_argument(str(band))
    if len(tokens) != 1:
        raise ValueError(f"Expected one band name, got {band!r}")
    tok = tokens[0]
    key = _norm_band_name(tok)
    want = _TOKEN_TO_DESC_LABELS.get(key, {key})
    for bidx, label in _band_description_labels(src):
        if label in want:
            return bidx
    if fallback_index is not None:
        return int(fallback_index)
    available = [label for _, label in _band_description_labels(src)]
    raise KeyError(f"No band matches {band!r}. Labels in file (band order): {available}")


def read_band_by_name(tiff_fn: str, band, *, fallback_index: int | None = None, dtype=np.float32):
    with rasterio.open(tiff_fn) as src:
        idx = resolve_band_index(src, band, fallback_index=fallback_index)
        return np.asarray(src.read(idx), dtype=dtype)


def landsat_collection2_qa_pixel_usable(qa: np.ndarray, *, strict: bool = False) -> np.ndarray:
    q = np.asarray(qa, dtype=np.uint16)
    if not strict:
        return (q & (1 << 3)) == 0
    fill = (q & 1) != 0
    dilated = (q & (1 << 1)) != 0
    cirrus = (q & (1 << 2)) != 0
    cloud = (q & (1 << 3)) != 0
    shadow = (q & (1 << 4)) != 0
    return ~(fill | dilated | cirrus | cloud | shadow)


def get_epsg_from_geojson(geojson_path: str) -> str:
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "crs" not in data:
        return "4326"
    crs_string = data["crs"]["properties"]["name"]
    upper = str(crs_string).upper()
    if "CRS84" in upper or "CRS:84" in upper:
        return "4326"
    if "EPSG" in upper:
        code = str(crs_string).split("::")[-1].split(":")[-1]
        if code.isdigit():
            return code
    if "OGC" in upper:
        return "4326"
    return str(crs_string).split("::")[-1]


def _feature_name(props: dict) -> str:
    if "name" in props:
        return str(props["name"])
    return str(props.get("GISID"))


def load_transects_for_tiff(
    transect_fn: str,
    tiff_fn: str,
    selected_transect_names: list[str] | None = None,
) -> dict:
    tiff_epsg = get_epsg(tiff_fn)
    transect_epsg = get_epsg_from_geojson(transect_fn)
    with open(transect_fn, "r", encoding="utf-8") as f:
        transects = json.load(f)

    if selected_transect_names is not None:
        selected = {str(n) for n in selected_transect_names}
        kept = [
            transect
            for transect in transects["features"]
            if _feature_name(transect["properties"]) in selected
        ]
        transects = {**transects, "features": kept}

    if tiff_epsg != transect_epsg:
        if transect_epsg is None:
            raise ValueError(
                f"Cannot reproject {transect_fn}: missing crs, and TIFF EPSG "
                f"({tiff_epsg}) differs from unknown transect CRS"
            )
        for transect in transects["features"]:
            transect_line = np.asarray(transect["geometry"]["coordinates"], dtype=float)
            if transect_line.ndim == 2 and transect_line.shape[1] >= 3:
                transect_line = transect_line[:, :2]
            transect["geometry"]["coordinates"] = convert_coor_arr_epsg(
                transect_line, transect_epsg, tiff_epsg
            )
    return transects
