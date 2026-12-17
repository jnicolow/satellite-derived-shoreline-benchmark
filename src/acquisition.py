"""UTC acquisition times for GEE scene filenames."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd

_LANDSAT = frozenset({"L5", "L7", "L8", "L9"})
_S2_PS = frozenset({"S2", "PS"})
_STEM_RE = re.compile(
    r"^(?P<sat>L5|L7|L8|L9|S2|PS)_(?P<date>\d{8})_(?P<suf>\d{6})(?:\..*)?$",
    re.IGNORECASE,
)


def _is_hhmmss(suf: str) -> bool:
    if len(suf) != 6 or not suf.isdigit():
        return False
    hh, mm, ss = int(suf[:2]), int(suf[2:4]), int(suf[4:6])
    return 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59


def parse_stem(stem: str):
    name = Path(stem).name
    m = _STEM_RE.match(Path(name).stem if name.lower().endswith((".tif", ".json", ".npy")) else name)
    if not m:
        m = _STEM_RE.match(Path(name).stem)
    if not m:
        return None
    return m.group("sat").upper(), m.group("date"), m.group("suf")


def sidecar_path_for_tiff(tiff_fn) -> Path:
    path = Path(tiff_fn)
    return path.with_name(path.name.split(".")[0] + ".json")


def timestamp_for_tiff(tiff_fn, *, satname: str | None = None) -> dt.datetime:
    path = Path(tiff_fn)
    parsed = parse_stem(path.name)
    if parsed is None:
        raise ValueError(f"Cannot parse scene stem: {path.name!r}")
    sat, date, suf = parsed
    if sat in _LANDSAT:
        side = sidecar_path_for_tiff(path)
        if side.is_file():
            data = json.loads(side.read_text(encoding="utf-8"))
            iso = data.get("ACQUISITION_TIME_ISO")
            if iso:
                ts = pd.Timestamp(iso)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("UTC").tz_localize(None)
                return ts.to_pydatetime()
            raw = data.get("ACQUISITION_TIME_UTC")
            if raw:
                return dt.datetime.strptime(str(raw), "%Y%m%d_%H%M%S")
        return dt.datetime.strptime(date, "%Y%m%d").replace(hour=12)
    if sat in _S2_PS or _is_hhmmss(suf):
        return dt.datetime.strptime(f"{date}_{suf}", "%Y%m%d_%H%M%S")
    if satname:
        return dt.datetime.strptime(date, "%Y%m%d").replace(hour=12)
    raise ValueError(f"Cannot resolve acquisition time for {tiff_fn!r}")
