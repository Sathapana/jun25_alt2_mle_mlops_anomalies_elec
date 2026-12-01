"""Ingénierie des variables météorologiques (inertie thermique EWMA 24h, HDD, CDD)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from anomalies_elec.config import PreprocessingConfig


def add_weather_features(
    df: pd.DataFrame,
    config: PreprocessingConfig | None = None,
    step_minutes: int = 30,
) -> pd.DataFrame:
    """Calcule `temp_ewma_24h`, `hdd` (degrés-jours chauffage) et `cdd` (climatisation) par `unique_id`.

    Les seuils par défaut (`15.1 °C` / `21.7 °C`) et le lissage 24h proviennent de l'EDA Phase 1.
    """
    if "temperature_2m" not in df.columns:
        raise ValueError("La colonne `temperature_2m` est requise pour calculer les features météo.")

    cfg = config or PreprocessingConfig()
    if df.empty:
        out = df.copy()
        out["temp_ewma_24h"] = pd.Series(dtype="float64")
        out["hdd"] = pd.Series(dtype="float64")
        out["cdd"] = pd.Series(dtype="float64")
        return out

    out = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
    out["temperature_2m"] = pd.to_numeric(out["temperature_2m"], errors="coerce")

    span_steps = max(1, int(round(cfg.temp_ewma_hours * 60 / step_minutes)))
    out["temp_ewma_24h"] = (
        out.groupby("unique_id", group_keys=False)["temperature_2m"]
        .transform(lambda s: s.ewm(span=span_steps, adjust=False).mean())
        .astype("float64")
    )

    valid_temp = out["temp_ewma_24h"].notna()
    out["hdd"] = np.where(
        valid_temp,
        np.maximum(0.0, cfg.heating_threshold_c - out["temp_ewma_24h"]),
        np.nan,
    ).astype("float64")
    out["cdd"] = np.where(
        valid_temp,
        np.maximum(0.0, out["temp_ewma_24h"] - cfg.cooling_threshold_c),
        np.nan,
    ).astype("float64")
    return out
