"""Morphological cleanup and shoreline contour extraction."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage import measure
from skimage.morphology import (
    closing,
    dilation,
    disk,
    erosion,
    rectangle,
    remove_small_objects,
)


def remove_small_objects_filter(binary_image, min_area_zero=1000, min_area_one=1000):
    binary_image = remove_small_objects(
        ~binary_image, max_size=min_area_one, connectivity=1
    )
    binary_image = remove_small_objects(
        ~binary_image, max_size=min_area_zero, connectivity=1
    )
    return binary_image


def process_img_classif(
    im_classif,
    min_land_size=1000,
    min_water_size=1000,
    erosion_flag=True,
    dilation_flag=True,
):
    if len(im_classif.shape) == 3:
        im_classif = im_classif[..., 0]
    processed = im_classif.astype(bool)
    if erosion_flag:
        processed = erosion(processed)
    if dilation_flag:
        processed = dilation(processed, rectangle(5, 5))
    processed = remove_small_objects_filter(
        processed, min_area_one=min_land_size, min_area_zero=min_water_size
    )
    return processed.astype(int)


def extract_contours_raw(im_classif: np.ndarray):
    iso_value = 0.5
    im_classif = 1 - im_classif
    return measure.find_contours(
        im_classif, iso_value, fully_connected="low", positive_orientation="low"
    )


def split_contour_by_gaps(coords: np.ndarray) -> list:
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[0] < 2:
        return [coords] if coords.size else []
    distances = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    if distances.size == 0:
        return [coords]
    threshold = np.mean(distances) + 2 * np.std(distances)
    large_gaps = np.where(distances > threshold)[0]
    if large_gaps.size == 0:
        return [coords]
    segments = []
    last = 0
    for gap_index in large_gaps:
        split_index = gap_index + 1
        segments.append(coords[last:split_index])
        last = split_index
    segments.append(coords[last:])
    return [seg for seg in segments if len(seg) >= 2]


def crop_shoreline_with_im_mask(contour, usable_data_mask, max_dist: float = 5.0):
    usable = np.squeeze(np.asarray(usable_data_mask)).astype(bool)
    dist_to_unusable = distance_transform_edt(usable)
    contour = np.asarray(contour, dtype=float)
    if contour.ndim != 2 or contour.shape[0] == 0:
        return np.empty((0, 2), dtype=float)
    sampled = map_coordinates(
        dist_to_unusable,
        [contour[:, 0], contour[:, 1]],
        order=1,
        mode="nearest",
    )
    return contour[sampled > float(max_dist)]


def process_extracted_contours(contours, usable_data_mask, max_dist: float = 5.0):
    processed = []
    for contour in contours:
        contour = crop_shoreline_with_im_mask(contour, usable_data_mask, max_dist=max_dist)
        if contour.shape[0] == 0:
            continue
        processed.extend(split_contour_by_gaps(contour))
    return processed


def morpho_clean_udm_usable_mask(usable_mask, disk_radius=2, remove_small_unusable=None):
    m = np.asarray(usable_mask, dtype=bool)
    m = np.squeeze(m)
    if m.ndim != 2:
        raise ValueError(f"usable mask must be 2D after squeeze, got shape {m.shape}")
    r = int(disk_radius)
    if r > 0:
        m = closing(m, disk(r))
    if remove_small_unusable is not None and remove_small_unusable > 0:
        bad = ~m
        bad = remove_small_objects(bad, max_size=int(remove_small_unusable) - 1, connectivity=2)
        m = ~bad
    return m
