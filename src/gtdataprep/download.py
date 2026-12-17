"""Helpers for fetching public ground-truth survey files."""

from __future__ import annotations

import os
from glob import glob
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src.gtdataprep import processgroundtruthdata
from src.sites import CONTOUR_LEVELS, ground_truth_csv, ground_truth_dir


def ensure_site_dirs(sitename: str, data_dir: str = "data") -> tuple[Path, Path]:
    site_dir = ground_truth_dir(sitename, data_dir)
    raw_dir = site_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return site_dir, raw_dir


def download_duck_netcdfs(data_dir: str = "data", min_year: int = 1984) -> list[str]:
    """Download FRF Duck elevation-transect NetCDF files from the public THREDDS catalog."""
    import ssl
    from bs4 import BeautifulSoup
    import urllib3

    if not os.environ.get("PYTHONHTTPSVERIFY", "") and getattr(ssl, "_create_unverified_context", None):
        ssl._create_default_https_context = ssl._create_unverified_context

    _, raw_dir = ensure_site_dirs("northcarolinaduck", data_dir)
    http = urllib3.PoolManager()
    url_catalog = (
        "https://chlthredds.erdc.dren.mil/thredds/catalog/frf/"
        "geomorphology/elevationTransects/survey/data/catalog.html"
    )
    response = http.request("GET", url_catalog)
    soup = BeautifulSoup(response.data, "html.parser")
    names = []
    for text in soup.text.split(".nc"):
        fn = text[text.find("FRF") :] if "FRF" in text else ""
        if not fn:
            continue
        date = fn[-8:]
        if not date.isdigit() or int(date[:4]) < min_year:
            continue
        names.append(fn)

    server = (
        "https://chlthredds.erdc.dren.mil/thredds/fileServer/frf/"
        "geomorphology/elevationTransects/survey/data/"
    )
    saved = []
    for fn in tqdm(names, desc="Duck NetCDF"):
        dest = raw_dir / f"{fn}.nc"
        if dest.exists():
            saved.append(str(dest))
            continue
        url = server + fn + ".nc"
        while True:
            try:
                r = requests.get(url, allow_redirects=True, timeout=120)
                if r.status_code == 200:
                    dest.write_bytes(r.content)
                    saved.append(str(dest))
                else:
                    print(f"Failed to download {fn}: HTTP {r.status_code}")
                break
            except requests.exceptions.RequestException as exc:
                print(f"Network error on {fn}: {exc}. Retrying...")
    return saved


def download_hasaki_csv(data_dir: str = "data", overwrite: bool = False) -> str:
    _, raw_dir = ensure_site_dirs("japanhasaki", data_dir)
    dest = raw_dir / "Data.csv"
    return processgroundtruthdata.download_hasaki_csv(str(dest), overwrite=overwrite)


def save_ground_truth_csv(sitename: str, df: pd.DataFrame, data_dir: str = "data") -> Path:
    path = ground_truth_csv(sitename, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Wrote {path} ({len(df)} surveys)")
    return path


def msl_contour(sitename: str) -> float:
    return float(CONTOUR_LEVELS[sitename]["MSL"])
