"""Pipeline de prétraitement Phase 2 (Étapes 1 à 5) : standardisation 30 min, qualité,
imputation contrôlée, calendrier FR, météo, transformation Box-Cox et partitionnement Parquet.

Usage CLI :
    uv run python -m anomalies_elec.features.preprocess
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anomalies_elec.config import AppConfig, load_config
from anomalies_elec.features.calendar_fr import enrich_french_calendar
from anomalies_elec.features.weather_features import add_weather_features
from anomalies_elec.ingestion.backfill import normalize_export, read_partitions
from anomalies_elec.ingestion.quality import apply_quality_checks
from anomalies_elec.ingestion.realtime import drop_unpublished_tail
from anomalies_elec.ingestion.weather_client import join_weather_to_series
from anomalies_elec.storage.base import get_store

logger = logging.getLogger(__name__)

PARTITION_FILE = "data.parquet"
REPORT_FILE = "_preprocessing_report.json"

NUMERIC_ECO2MIX_COLS = (
    "consommation",
    "prevision_j1",
    "prevision_j",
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
    "taux_co2",
    "ech_comm_angleterre",
    "ech_comm_espagne",
    "ech_comm_italie",
    "ech_comm_suisse",
    "ech_comm_allemagne_belgique",
    "fioul_tac",
    "fioul_cogen",
    "fioul_autres",
    "gaz_tac",
    "gaz_cogen",
    "gaz_ccg",
    "gaz_autres",
    "hydraulique_fil_eau_eclusee",
    "hydraulique_lacs",
    "hydraulique_step_turbinage",
    "bioenergies_dechets",
    "bioenergies_biomasse",
    "bioenergies_biogaz",
    "stockage_batterie",
    "destockage_batterie",
    "eolien_terrestre",
    "eolien_offshore",
)


def _freq_to_minutes(freq: str) -> int:
    minutes = int(pd.to_timedelta(freq).total_seconds() // 60)
    if minutes <= 0:
        raise ValueError(f"Fréquence cible invalide : {freq}")
    return minutes


def standardize_raw_eco2mix(
    df: pd.DataFrame,
    unique_id: str = "FR",
    target_freq: str = "30min",
) -> pd.DataFrame:
    """Standardise un jeu éCO2mix brut en UTC au pas cible (`30min`), avec coercion numérique des `'ND'`."""
    if df.empty:
        return pd.DataFrame(columns=["unique_id", "ds", "y", "prevision_j1", "prevision_j"])

    out = df.copy()
    if "ds" not in out.columns:
        if "date_heure" in out.columns:
            out["ds"] = out["date_heure"]
        else:
            raise ValueError("La colonne `ds` (ou `date_heure`) est requise.")

    out["ds"] = pd.to_datetime(out["ds"], utc=True)

    step_min = _freq_to_minutes(target_freq)
    if step_min == 30:
        out = out.loc[out["ds"].dt.minute.isin([0, 30]) & (out["ds"].dt.second == 0)].copy()
    elif step_min == 60:
        out = out.loc[(out["ds"].dt.minute == 0) & (out["ds"].dt.second == 0)].copy()

    for col in NUMERIC_ECO2MIX_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "unique_id" not in out.columns:
        out["unique_id"] = unique_id
    else:
        out["unique_id"] = out["unique_id"].fillna(unique_id).astype(str)

    if "y" not in out.columns:
        if "consommation" not in out.columns:
            raise ValueError("La colonne `y` ou `consommation` est requise.")
        out["y"] = out["consommation"]
    else:
        out["y"] = pd.to_numeric(out["y"], errors="coerce")

    for col in ("prevision_j1", "prevision_j"):
        if col not in out.columns:
            out[col] = np.nan

    out = (
        out.sort_values(["unique_id", "ds"])
        .drop_duplicates(subset=["unique_id", "ds"], keep="last")
        .reset_index(drop=True)
    )
    return out


def impute_short_gaps(
    df: pd.DataFrame,
    target_freq: str = "30min",
    max_impute_gap_minutes: int = 60,
) -> pd.DataFrame:
    """Réindexe sur une grille UTC continue et interpole uniquement les trous intérieurs <= `max_impute_gap_minutes`.

    - Les trous courts (<= 1 h, soit <= 2 pas à 30 min, ex. passage heure d'hiver) sont interpolés
      linéairement avec `is_imputed = True`, tout en conservant le `quality_flag` d'origine.
    - Les trous longs (> 1 h) et les bords restent `NaN` (`is_imputed = False`).
    """
    if df.empty:
        out = df.copy()
        out["is_imputed"] = pd.Series(dtype=bool)
        out["dq_valid"] = pd.Series(dtype=bool)
        return out

    step_min = _freq_to_minutes(target_freq)
    max_steps = max(0, max_impute_gap_minutes // step_min)

    frames: list[pd.DataFrame] = []
    for uid, group in df.groupby("unique_id", sort=True):
        g = group.sort_values("ds").drop_duplicates(subset=["ds"], keep="last").set_index("ds")
        full_grid = pd.date_range(g.index.min(), g.index.max(), freq=target_freq, tz="UTC")
        reindexed = g.reindex(full_grid)
        reindexed.index.name = "ds"
        reindexed["unique_id"] = uid

        if "quality_flag" not in reindexed.columns:
            reindexed["quality_flag"] = "OK"
        reindexed["quality_flag"] = reindexed["quality_flag"].fillna("MISSING_GAP")

        was_na = reindexed["y"].isna()
        run_id = (~was_na).cumsum()
        run_lengths = was_na.groupby(run_id).transform("sum")

        # Un trou n'est intérieur que s'il existe au moins un point valide avant et après
        has_valid_before = (~was_na).cummax()
        has_valid_after = (~was_na).iloc[::-1].cummax().iloc[::-1]
        short_interior = was_na & has_valid_before & has_valid_after & (run_lengths <= max_steps)

        interpolated = reindexed["y"].interpolate(method="time")
        reindexed["y"] = np.where(short_interior, interpolated, reindexed["y"]).astype("float64")
        reindexed["is_imputed"] = (was_na & reindexed["y"].notna()).astype(bool)
        reindexed["dq_valid"] = (reindexed["quality_flag"] == "OK").astype(bool)

        frames.append(reindexed.reset_index())

    return pd.concat(frames, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def add_effective_weekly_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `y_lag_effective_7d` : dernière observation de même `(unique_id, day_of_week_effective, local_slot)`."""
    if df.empty:
        out = df.copy()
        out["y_lag_effective_7d"] = pd.Series(dtype="float64")
        return out

    required = ("unique_id", "day_of_week_effective", "local_slot", "y")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes requises manquantes pour `y_lag_effective_7d`: {missing}")

    out = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
    out["y_lag_effective_7d"] = (
        out.groupby(["unique_id", "day_of_week_effective", "local_slot"])["y"].shift(1).astype("float64")
    )
    return out


def add_boxcox_target(df: pd.DataFrame, lam: float = 0.19) -> pd.DataFrame:
    """Ajoute `y_boxcox` pour stabiliser la variance saisonnière sans altérer `y` (MW bruts)."""
    if df.empty:
        out = df.copy()
        out["y_boxcox"] = pd.Series(dtype="float64")
        return out

    out = df.copy()
    y_vals = pd.to_numeric(out["y"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_vals) & (y_vals > 0.0)
    transformed = np.full_like(y_vals, np.nan, dtype=float)
    if abs(lam) <= 1e-12:
        transformed[valid] = np.log(y_vals[valid])
    else:
        transformed[valid] = (np.power(y_vals[valid], lam) - 1.0) / lam
    out["y_boxcox"] = transformed.astype("float64")
    return out


def preprocess_series(
    raw_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Enchaîne les étapes 1 à 5 du prétraitement sur un DataFrame éCO2mix en mémoire."""
    cfg = config or load_config()
    prep = cfg.preprocessing
    step_min = _freq_to_minutes(prep.target_freq)

    std_df = standardize_raw_eco2mix(
        raw_df,
        unique_id=cfg.project.default_unique_id,
        target_freq=prep.target_freq,
    )
    if std_df.empty:
        return std_df

    checked_df = apply_quality_checks(std_df, config=cfg.ingestion, expected_freq=prep.target_freq)
    imputed_df = impute_short_gaps(
        checked_df,
        target_freq=prep.target_freq,
        max_impute_gap_minutes=prep.max_impute_gap_minutes,
    )
    cal_df = enrich_french_calendar(
        imputed_df,
        timezone=cfg.project.timezone,
        holiday_window_days=prep.holiday_window_days,
    )

    if weather_df is not None and not weather_df.empty:
        with_weather = join_weather_to_series(
            cal_df,
            weather_df,
            default_unique_id=cfg.project.default_unique_id,
        )
    else:
        with_weather = cal_df.copy()
        with_weather["temperature_2m"] = np.nan

    feat_df = add_weather_features(with_weather, config=prep, step_minutes=step_min)
    feat_df = add_effective_weekly_lag(feat_df)
    feat_df = add_boxcox_target(feat_df, lam=prep.boxcox_lambda)
    return feat_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def write_processed_partitions(df: pd.DataFrame, root: Path) -> list[Path]:
    """Écrit la couche traitée en partitions annuelles atomiques (`root/year=YYYY/data.parquet`)."""
    written: list[Path] = []
    if df.empty:
        return written

    ds_utc = pd.to_datetime(df["ds"], utc=True)
    for year, part in df.groupby(ds_utc.dt.year):
        part_dir = root / f"year={year}"
        part_dir.mkdir(parents=True, exist_ok=True)
        target = part_dir / PARTITION_FILE
        tmp = part_dir / (PARTITION_FILE + ".tmp")
        part.to_parquet(tmp, index=False)
        os.replace(tmp, target)
        written.append(target)
    return written


def read_processed_partitions(root: Path) -> pd.DataFrame:
    """Relit toutes les partitions annuelles prétraitées, triées par `(unique_id, ds)`."""
    files = sorted(root.glob(f"year=*/{PARTITION_FILE}"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["ds"] = pd.to_datetime(df["ds"], utc=True)
    sort_cols = ["unique_id", "ds"] if "unique_id" in df.columns else ["ds"]
    return df.sort_values(sort_cols).reset_index(drop=True)


def _load_local_raw_national(cfg: AppConfig) -> pd.DataFrame:
    """Charge `eco2mix_national_cons_def` et `eco2mix_national_tr` locaux (priorité `cons_def`)."""
    raw_root = Path(cfg.storage.data_dir) / cfg.storage.raw_subdir
    cons_root = raw_root / cfg.ingestion.datasets["national_cons_def"].replace("-", "_")
    cons_df = read_partitions(cons_root)
    if not cons_df.empty:
        cons_df["data_source"] = "cons_def"

    tr_exports = raw_root / cfg.ingestion.datasets["national_tr"].replace("-", "_") / "exports"
    tr_files = sorted(tr_exports.glob("*.parquet"))
    tr_df = pd.DataFrame()
    if tr_files:
        raw_tr = pd.read_parquet(tr_files[-1])
        clean_tr, _ = normalize_export(raw_tr, timezone=cfg.project.timezone)
        clean_tr["y"] = pd.to_numeric(clean_tr["consommation"], errors="coerce")
        clean_tr = drop_unpublished_tail(clean_tr, pd.Timestamp(datetime.now(UTC))).drop(columns=["y"])
        clean_tr["data_source"] = "national_tr"
        tr_df = clean_tr

    if cons_df.empty and tr_df.empty:
        raise FileNotFoundError(
            f"Aucune donnée brute trouvée sous {raw_root}. Exécuter d'abord `backfill` et `realtime --catch-up`."
        )
    if cons_df.empty:
        return tr_df
    if tr_df.empty:
        return cons_df

    cons_ds = set(pd.to_datetime(cons_df["ds"], utc=True))
    tr_only = tr_df.loc[~pd.to_datetime(tr_df["ds"], utc=True).isin(cons_ds)].copy()
    common_cols = [c for c in cons_df.columns if c in tr_only.columns]
    return pd.concat([cons_df, tr_only[common_cols]], ignore_index=True)


def run_preprocessing(config: AppConfig | None = None) -> dict[str, Any]:
    """Exécute le pipeline complet Phase 2 sur les données nationales locales et écrit les partitions."""
    cfg = config or load_config()
    raw_df = _load_local_raw_national(cfg)

    store = get_store(cfg.storage)
    weather_df = store.read_weather(
        layer=cfg.storage.processed_subdir,
        name="weather",
        unique_id=cfg.project.default_unique_id,
    )

    processed_df = preprocess_series(raw_df, weather_df=weather_df, config=cfg)

    out_root = Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / cfg.preprocessing.level_subdir
    written = write_processed_partitions(processed_df, out_root)

    report: dict[str, Any] = {
        "rows": int(len(processed_df)),
        "start_ds": processed_df["ds"].min().isoformat() if not processed_df.empty else None,
        "end_ds": processed_df["ds"].max().isoformat() if not processed_df.empty else None,
        "target_freq": cfg.preprocessing.target_freq,
        "quality_flags": {str(k): int(v) for k, v in processed_df["quality_flag"].value_counts().items()},
        "is_imputed_count": int(processed_df["is_imputed"].sum()),
        "dq_valid_count": int(processed_df["dq_valid"].sum()),
        "remaining_y_na": int(processed_df["y"].isna().sum()),
        "weather_non_null": int(processed_df["temperature_2m"].notna().sum()),
        "partitions_written": len(written),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / REPORT_FILE).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prétraitement Phase 2 éCO2mix national (30 min UTC).")
    parser.add_argument("--config", default=None, help="Chemin vers le fichier YAML de configuration")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config) if args.config else load_config()
    report = run_preprocessing(config=cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
