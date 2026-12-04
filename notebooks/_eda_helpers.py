"""Shared helpers for Phase 1 Exploratory Data Analysis (EDA) notebooks.

Provides unified 30-min UTC loading, numeric coercion, weather joining,
Matplotlib styling, PNG asset export, and JSON metric persistence.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anomalies_elec.config import load_config
from anomalies_elec.ingestion.backfill import read_partitions
from anomalies_elec.ingestion.realtime import drop_unpublished_tail, normalize_export
from anomalies_elec.ingestion.weather_client import join_weather_to_series
from anomalies_elec.storage.base import get_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "docs" / "assets" / "eda"
METRICS_DIR = PROJECT_ROOT / "data" / "processed" / "eda_metrics"

GENERATION_AND_EXCHANGE_COLS = (
    "fioul",
    "charbon",
    "gaz",
    "nucleaire",
    "eolien",
    "solaire",
    "hydraulique",
    "pompage",
    "bioenergies",
    "ech_physiques",
)

NUMERIC_COLS = (
    "consommation",
    "prevision_j1",
    "prevision_j",
    *GENERATION_AND_EXCHANGE_COLS,
    "taux_co2",
    "ech_comm_angleterre",
    "ech_comm_espagne",
    "ech_comm_italie",
    "ech_comm_suisse",
    "ech_comm_allemagne_belgique",
    "gaz_cogen",
)


def configure_matplotlib() -> None:
    """Apply clean, readable Matplotlib defaults for exported report figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def save_fig(fig: plt.Figure, filename: str, dpi: int = 120) -> Path:
    """Save figure under docs/assets/eda/ and return its path."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / filename
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out


def save_metrics(name: str, payload: dict[str, Any]) -> Path:
    """Persist structured EDA metrics as JSON for docs/eda-findings.md."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = METRICS_DIR / f"{name}.json"

    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return obj.isoformat()
        return str(obj)

    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    return out


def load_raw_cons_def() -> pd.DataFrame:
    """Load the full consolidated historical national eCO2mix dataset."""
    cfg = load_config()
    root = PROJECT_ROOT / cfg.storage.data_dir / cfg.storage.raw_subdir / "eco2mix_national_cons_def"
    return read_partitions(root)


def load_raw_realtime() -> pd.DataFrame:
    """Load the latest real-time catch-up export, normalized to UTC with future tail removed."""
    cfg = load_config()
    exports_dir = PROJECT_ROOT / cfg.storage.data_dir / cfg.storage.raw_subdir / "eco2mix_national_tr" / "exports"
    files = sorted(exports_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No realtime export found in {exports_dir}")
    raw = pd.read_parquet(files[-1])
    clean, _ = normalize_export(raw, timezone=cfg.project.timezone)
    clean["y"] = pd.to_numeric(clean["consommation"], errors="coerce")
    now_utc = pd.Timestamp(datetime.now(UTC))
    clean = drop_unpublished_tail(clean, now_utc)
    return clean.drop(columns=["y"])


def standardize_to_30min(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize an eCO2mix DataFrame to the unified 30-min UTC grid (:00 and :30)."""
    out = df.copy()
    out["ds"] = pd.to_datetime(out["ds"], utc=True)
    out = out.loc[out["ds"].dt.minute.isin([0, 30])].copy()
    for col in NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.sort_values("ds").drop_duplicates(subset=["ds"], keep="last").reset_index(drop=True)
    return out


def load_weather_fr() -> pd.DataFrame:
    """Load national population-weighted Open-Meteo temperature series ('FR')."""
    cfg = load_config()
    data_dir = Path(cfg.storage.data_dir)
    if not data_dir.is_absolute():
        cfg.storage.data_dir = str(PROJECT_ROOT / data_dir)
    store = get_store(cfg.storage)
    return store.read_weather(layer=cfg.storage.processed_subdir, name="weather", unique_id="FR")


def load_unified_30min_dataset() -> pd.DataFrame:
    """Load combined cons-def + non-overlapping tr on a unified 30-min UTC grid with FR weather."""
    cons = standardize_to_30min(load_raw_cons_def())
    cons["data_source"] = "cons_def"

    tr = standardize_to_30min(load_raw_realtime())
    tr["data_source"] = "national_tr"

    # Prefer consolidated historical records wherever timestamps overlap
    tr_only = tr.loc[~tr["ds"].isin(set(cons["ds"]))].copy()
    common_cols = [c for c in cons.columns if c in tr_only.columns]
    combined = pd.concat([cons, tr_only[common_cols]], ignore_index=True)
    combined = combined.sort_values("ds").reset_index(drop=True)

    combined["unique_id"] = "FR"
    combined["y"] = pd.to_numeric(combined["consommation"], errors="coerce")

    weather = load_weather_fr()
    combined = join_weather_to_series(combined, weather, default_unique_id="FR")
    return combined
