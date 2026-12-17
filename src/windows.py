"""Download-window construction from ground-truth survey dates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.sites import download_policy


def merge_date_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x[0])
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + pd.Timedelta(days=1):
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in merged]


def chunk_date_intervals(intervals, max_segment_days: int = 150):
    if max_segment_days is None:
        return list(intervals)
    chunked = []
    for start, end in intervals:
        cur = pd.Timestamp(start)
        end = pd.Timestamp(end)
        while cur <= end:
            chunk_end = min(cur + pd.Timedelta(days=max_segment_days - 1), end)
            chunked.append((cur, chunk_end))
            cur = chunk_end + pd.Timedelta(days=1)
    return chunked


def intervals_to_timeframes_df(intervals) -> pd.DataFrame:
    cols = ["start_date", "end_date", "duration_days", "count"]
    rows = []
    for start, end in intervals:
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        rows.append(
            {
                "start_date": start,
                "end_date": end,
                "duration_days": int((end - start).days),
                "count": np.nan,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def _gt_survey_dates(
    gt_csv: str | Path,
    *,
    earliest_timestamp: str | None = None,
    landsat_era_start: str = "1986-01-01",
) -> pd.Series:
    df = pd.read_csv(gt_csv)
    dates = pd.to_datetime(df["date"]).dropna().sort_values().drop_duplicates().reset_index(drop=True)
    if earliest_timestamp:
        dates = dates[dates >= pd.Timestamp(earliest_timestamp)]
    if landsat_era_start:
        dates = dates[dates >= pd.Timestamp(landsat_era_start)]
    return dates.reset_index(drop=True)


def desired_download_intervals(
    gt_csv: str | Path,
    sitename: str,
    *,
    policy: str | None = None,
    earliest_timestamp: str | None = None,
    landsat_era_start: str = "1986-01-01",
):
    policy = policy or download_policy(sitename)
    dates = _gt_survey_dates(
        gt_csv,
        earliest_timestamp=earliest_timestamp,
        landsat_era_start=landsat_era_start,
    )
    if len(dates) == 0:
        return [], policy

    if policy == "full_span":
        intervals = [(dates.iloc[0].normalize(), dates.iloc[-1].normalize())]
    elif policy == "survey_centered_365d":
        half = 182
        intervals = [
            (
                (d - pd.Timedelta(days=half)).normalize(),
                (d + pd.Timedelta(days=half)).normalize(),
            )
            for d in dates
        ]
    else:
        raise ValueError(f"Unknown download policy {policy!r} for site {sitename!r}")

    cut = pd.Timestamp(landsat_era_start) if landsat_era_start else None
    clipped = []
    for start, end in intervals:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if cut is not None:
            if end < cut:
                continue
            if start < cut:
                start = cut
        clipped.append((start.normalize(), end.normalize()))
    return merge_date_intervals(clipped), policy


def download_windows_for_site(
    gt_csv: str | Path,
    sitename: str,
    *,
    max_segment_days: int = 150,
    landsat_era_start: str = "1986-01-01",
) -> tuple[pd.DataFrame, str]:
    """Return GEE-safe download windows and the site policy name."""
    intervals, policy = desired_download_intervals(
        gt_csv,
        sitename,
        landsat_era_start=landsat_era_start,
    )
    chunked = chunk_date_intervals(intervals, max_segment_days=max_segment_days)
    return intervals_to_timeframes_df(chunked), policy
