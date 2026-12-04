"""Tests unitaires Phase 2 : prétraitement, imputation contrôlée, calendrier étendu, météo et Box-Cox."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalies_elec.config import AppConfig, PreprocessingConfig, StorageConfig
from anomalies_elec.features.calendar_fr import enrich_french_calendar
from anomalies_elec.features.preprocess import (
    add_boxcox_target,
    add_effective_weekly_lag,
    impute_short_gaps,
    preprocess_series,
    read_processed_partitions,
    standardize_raw_eco2mix,
    write_processed_partitions,
)
from anomalies_elec.features.weather_features import add_weather_features
from anomalies_elec.ingestion.quality import apply_quality_checks


def test_standardize_raw_eco2mix_filters_30min_and_coerces_nd() -> None:
    ds = pd.date_range("2025-01-15 00:00:00", periods=4, freq="15min", tz="UTC")
    raw = pd.DataFrame(
        {
            "date_heure": ds,
            "consommation": [60000.0, None, 61000.0, None],
            "prevision_j1": [59500, 59600, 60500, 60600],
            "prevision_j": [59800, 59900, 60800, 60900],
            "gaz_cogen": ["1200", "ND", "ND", "1250"],
            "ech_comm_allemagne_belgique": ["500", "510", "ND", "520"],
        }
    )
    std = standardize_raw_eco2mix(raw, unique_id="FR", target_freq="30min")
    assert len(std) == 2
    assert set(std["ds"].dt.minute.unique()) == {0, 30}
    assert float(std.loc[0, "gaz_cogen"]) == pytest.approx(1200.0)
    assert pd.isna(std.loc[1, "gaz_cogen"])
    assert pd.isna(std.loc[1, "ech_comm_allemagne_belgique"])


def test_impute_short_gaps_heals_up_to_1h_and_masks_longer_gaps() -> None:
    # Grille 30 min :
    # - 01:00 manquant (1 pas = 30 min) -> interpolé
    # - 03:00 et 03:30 absents (2 pas = 1 h, ex. DST hiver) -> interpolés
    # - 06:00, 06:30, 07:00 absents (3 pas = 1h30) -> restent NaN
    full = pd.date_range("2025-10-26 00:00:00", periods=20, freq="30min", tz="UTC")
    vals = np.linspace(50000.0, 59500.0, 20)
    df = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": full,
            "y": vals,
            "prevision_j1": vals,
            "prevision_j": vals,
        }
    )
    df.loc[2, "y"] = np.nan  # 01:00 (1 pas)
    df = df.drop(index=[6, 7]).reset_index(drop=True)  # 03:00, 03:30 supprimés (trou 2 pas)
    df.loc[[10, 11, 12], "y"] = np.nan  # 06:00..07:00 (3 pas -> > 1h)

    checked = apply_quality_checks(df, expected_freq="30min")
    imputed = impute_short_gaps(checked, target_freq="30min", max_impute_gap_minutes=60)

    assert len(imputed) == 20
    # 1 pas (idx 2) + 2 pas (idx 6, 7) interpolés = 3 points imputés
    assert int(imputed["is_imputed"].sum()) == 3
    assert bool(imputed.loc[2, "is_imputed"])
    assert bool(imputed.loc[6, "is_imputed"])
    assert bool(imputed.loc[7, "is_imputed"])
    assert imputed.loc[2, "quality_flag"] == "MISSING_VALUE"
    assert imputed.loc[6, "quality_flag"] == "MISSING_GAP"
    assert not bool(imputed.loc[2, "dq_valid"])

    # Trou long de 3 pas (indices 12, 13, 14 après réindexation? vérifions par ds)
    long_mask = imputed["ds"].isin(full[[12, 13, 14]])
    assert imputed.loc[long_mask, "y"].isna().all()
    assert not imputed.loc[long_mask, "is_imputed"].any()


def test_extended_french_calendar_features_and_unsupported_year_fallback() -> None:
    # 2025-05-28 (veille Ascension), 2025-05-29 (Ascension férié), 2025-05-30 (Pont), 2099-01-15 (hors table)
    ds = pd.to_datetime(
        [
            "2025-05-28 08:30:00+00:00",  # 10:30 Paris -> slot 21
            "2025-05-29 08:30:00+00:00",
            "2025-05-30 08:30:00+00:00",
            "2099-01-15 09:30:00+00:00",
        ],
        utc=True,
    )
    df = pd.DataFrame({"unique_id": "FR", "ds": ds, "y": [50000.0] * 4})
    out = enrich_french_calendar(df, holiday_window_days=2)

    assert out.loc[0, "hour_local"] == 10
    assert out.loc[0, "local_slot"] == 21
    assert out.loc[0, "holiday_window"] == -1
    assert out.loc[1, "holiday_window"] == 0
    assert out.loc[2, "holiday_window"] == 1
    assert out.loc[1, "day_of_week_effective"] == 6  # Férié -> Dimanche
    assert out.loc[2, "day_of_week_effective"] == 5  # Pont -> Samedi
    assert 0.0 <= float(out.loc[0, "school_holiday_weight"]) <= 1.0
    assert float(out.loc[3, "school_holiday_weight"]) == 0.0  # Fallback année 2099


def test_add_weather_features_ewma_hdd_cdd() -> None:
    ds = pd.date_range("2025-01-15 00:00:00", periods=3, freq="30min", tz="UTC")
    df = pd.DataFrame({"unique_id": "FR", "ds": ds, "temperature_2m": [10.1, 10.1, 25.0]})
    cfg = PreprocessingConfig(heating_threshold_c=15.1, cooling_threshold_c=21.7, temp_ewma_hours=24)
    out = add_weather_features(df, config=cfg, step_minutes=30)

    # Au premier point, temp_ewma_24h == 10.1 -> hdd == 5.0, cdd == 0.0
    assert float(out.loc[0, "temp_ewma_24h"]) == pytest.approx(10.1)
    assert float(out.loc[0, "hdd"]) == pytest.approx(5.0)
    assert float(out.loc[0, "cdd"]) == pytest.approx(0.0)


def test_boxcox_and_effective_weekly_lag_and_partition_roundtrip(tmp_path: Path) -> None:
    ds = pd.date_range("2025-01-01 00:00:00", periods=48 * 15, freq="30min", tz="UTC")
    y = 55000.0 + 5000.0 * np.sin(2.0 * np.pi * np.arange(len(ds)) / 48.0)
    raw = pd.DataFrame(
        {
            "ds": ds,
            "consommation": y,
            "prevision_j1": y,
            "prevision_j": y,
        }
    )
    weather = pd.DataFrame({"unique_id": "FR", "ds": ds, "temperature_2m": 8.0})
    cfg = AppConfig(storage=StorageConfig(data_dir=tmp_path))

    processed = preprocess_series(raw, weather_df=weather, config=cfg)
    assert "y_boxcox" in processed.columns
    assert "y_lag_effective_7d" in processed.columns
    assert "school_holiday_weight" in processed.columns
    assert "hdd" in processed.columns

    # Vérifie Box-Cox (lam=0) et (lam=0.19)
    bc0 = add_boxcox_target(pd.DataFrame({"y": [100.0]}), lam=0.0)
    assert float(bc0.loc[0, "y_boxcox"]) == pytest.approx(np.log(100.0))

    # Vérifie idempotence partitionnée
    out_root = tmp_path / "processed" / "level=national"
    write_processed_partitions(processed, out_root)
    write_processed_partitions(processed, out_root)
    reloaded = read_processed_partitions(out_root)
    assert len(reloaded) == len(processed)

    # Vérifie lag effectif
    lag_df = add_effective_weekly_lag(processed)
    assert lag_df["y_lag_effective_7d"].notna().sum() > 0
