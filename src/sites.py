"""Fourteen long-term ground-truth sites used in the shoreline benchmark."""

from __future__ import annotations

from pathlib import Path

SITE_META: dict[str, tuple[str, str]] = {
    "australiabyronbay": ("Byron Bay", "Australia"),
    "australiamonavale": ("Mona Vale", "Australia"),
    "australianarrabeen": ("Narrabeen", "Australia"),
    "australiastocktonbeach": ("Stockton Beach", "Australia"),
    "californiacardifsolana": ("Cardiff-Solana", "California"),
    "californiaimperial": ("Imperial Beach", "California"),
    "californiatorreypines": ("Torrey Pines", "California"),
    "englandperranporth": ("Perranporth", "England"),
    "englandslaptonsands": ("Slapton Sands", "England"),
    "francetrucvert": ("Truc Vert", "France"),
    "hawaiiwaikiki": ("Waikīkī", "Hawaiʻi"),
    "japanhasaki": ("Hasaki", "Japan"),
    "massachusettscapecod": ("Cape Cod", "Massachusetts"),
    "northcarolinaduck": ("Duck", "North Carolina"),
}

SITENAMES: tuple[str, ...] = tuple(SITE_META)

# Mean sea level contour used when converting profiles to shoreline chainage.
CONTOUR_LEVELS: dict[str, dict[str, float | None]] = {
    "australiabyronbay": {"MSL": 0.0, "MHWS": 0.7},
    "australiamonavale": {"MSL": 0.0, "MHWS": 0.7},
    "australianarrabeen": {"MSL": 0.0, "MHWS": 0.7},
    "australiastocktonbeach": {"MSL": 0.0, "MHWS": 0.7},
    "northcarolinaduck": {"MSL": -0.128, "MHWS": 0.457},
    "californiatorreypines": {"MSL": 0.774, "MHWS": 1.566},
    "californiacardifsolana": {"MSL": 0.774, "MHWS": 1.566},
    "californiaimperial": {"MSL": 0.774, "MHWS": 1.566},
    "francetrucvert": {"MSL": 0.0, "MHWS": 1.5},
    "hawaiiwaikiki": {"MSL": 0.0, "MHWS": 0.329},
    "massachusettscapecod": {"MSL": 0.0, "MHWS": None},
    "englandperranporth": {"MSL": 0.0, "MHWS": 3.3},
    "englandslaptonsands": {"MSL": 0.0, "MHWS": 2.3},
    "japanhasaki": {"MSL": 0.65, "MHWS": 1.25},
}

# Sparse NSW photogrammetry sites: download a year centered on each survey.
SURVEY_CENTERED_SITES: frozenset[str] = frozenset(
    {"australiabyronbay", "australiamonavale", "australiastocktonbeach"}
)

DATA_DIR = Path("data")
SITEINFO_DIR = DATA_DIR / "siteinfo"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
SAT_IMAGES_DIR = DATA_DIR / "sat_images"
PRED_MASKS_DIR = DATA_DIR / "pred_masks"
TRANSECT_INTERSECTIONS_DIR = DATA_DIR / "transect_intersections"
MODELS_DIR = DATA_DIR / "models"


def site_label(sitename: str) -> str:
    name, region = SITE_META[sitename]
    return f"{name}, {region}"


def siteinfo_file(sitename: str, suffix: str, data_dir: Path | str = DATA_DIR) -> Path:
    return Path(data_dir) / "siteinfo" / sitename / f"{sitename}_{suffix}"


def polygon_path(sitename: str, data_dir: Path | str = DATA_DIR) -> Path:
    return siteinfo_file(sitename, "polygon.geojson", data_dir)


def transects_path(sitename: str, data_dir: Path | str = DATA_DIR) -> Path:
    return siteinfo_file(sitename, "transects.geojson", data_dir)


def selected_transects_path(sitename: str, data_dir: Path | str = DATA_DIR) -> Path:
    return siteinfo_file(sitename, "selectedtransects.txt", data_dir)


def ground_truth_dir(sitename: str, data_dir: Path | str = DATA_DIR) -> Path:
    return Path(data_dir) / "ground_truth" / sitename


def ground_truth_csv(sitename: str, data_dir: Path | str = DATA_DIR) -> Path:
    return ground_truth_dir(sitename, data_dir) / f"{sitename}_transect_intersections.csv"


def load_selected_transect_names(
    sitename: str, data_dir: Path | str = DATA_DIR
) -> list[str] | None:
    path = selected_transects_path(sitename, data_dir)
    if not path.exists():
        return None
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def download_policy(sitename: str) -> str:
    """``full_span`` for most sites; ``survey_centered_365d`` for sparse NSW records."""
    if sitename in SURVEY_CENTERED_SITES:
        return "survey_centered_365d"
    return "full_span"
