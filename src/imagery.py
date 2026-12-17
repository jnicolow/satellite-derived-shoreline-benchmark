"""Google Earth Engine Landsat / Sentinel-2 downloads for the 14 benchmark sites."""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.sites import SITENAMES, ground_truth_csv, polygon_path
from src.windows import download_windows_for_site

BANDS = ["R", "G", "B", "NIR", "PAN", "UDM", "SWIR1", "SWIR2"]
BANDS_WITHOUT_PAN = [b for b in BANDS if b != "PAN"]
SPECIFIC_BAND_REQUESTS = {
    "L5": BANDS_WITHOUT_PAN,
    "L7": BANDS,
    "L8": BANDS,
    "L9": BANDS,
    "S2": BANDS_WITHOUT_PAN,
}


def write_download_windows(
    sitename: str,
    *,
    data_dir: str = "data",
    max_segment_days: int = 150,
) -> Path:
    gt_csv = ground_truth_csv(sitename, data_dir)
    if not gt_csv.exists():
        raise FileNotFoundError(
            f"Ground-truth intersections missing for {sitename}: {gt_csv}. "
            "Run 00_download_ground_truth.ipynb first."
        )
    windows, policy = download_windows_for_site(
        gt_csv, sitename, max_segment_days=max_segment_days
    )
    windows = windows.copy()
    windows["policy"] = policy
    out = Path(data_dir) / "ground_truth" / sitename / f"{sitename}_download_windows.csv"
    windows.to_csv(out, index=False)
    print(
        f"{sitename} [{policy}]: {len(windows)} windows, "
        f"max duration {int(windows['duration_days'].max()) if len(windows) else 0} days"
    )
    return out


def download_site_imagery(
    sitename: str,
    *,
    data_dir: str = "data",
    max_segment_days: int = 150,
) -> None:
    import geedownload

    poly = polygon_path(sitename, data_dir)
    if not poly.exists():
        raise FileNotFoundError(f"No AOI polygon for {sitename}: {poly}")

    windows_fn = write_download_windows(
        sitename, data_dir=data_dir, max_segment_days=max_segment_days
    )
    windows = pd.read_csv(windows_fn)
    if windows.empty:
        print(f"{sitename}: no download windows")
        return
    windows["start_date"] = pd.to_datetime(windows["start_date"])
    windows["end_date"] = pd.to_datetime(windows["end_date"])

    for _, row in tqdm(windows.iterrows(), total=len(windows), desc=sitename):
        start_date = row["start_date"].strftime("%Y-%m-%d")
        end_date = row["end_date"].strftime("%Y-%m-%d")
        if row["start_date"] < datetime.datetime(1986, 1, 1):
            start_date = "1986-01-01"
        if row["end_date"] <= datetime.datetime(1986, 1, 1):
            continue
        print(f"{sitename}: {start_date} :: {end_date}")
        geedownload.retrieve_imagery(
            sitename=sitename,
            start_date=start_date,
            end_date=end_date,
            data_dir=data_dir,
            polygon=None,
            proccess_downloads=True,
            specific_band_requests=SPECIFIC_BAND_REQUESTS,
        )


def download_all_sites(
    sitenames: list[str] | None = None,
    *,
    data_dir: str = "data",
    max_segment_days: int = 150,
) -> None:
    for sitename in sitenames or list(SITENAMES):
        download_site_imagery(
            sitename, data_dir=data_dir, max_segment_days=max_segment_days
        )
