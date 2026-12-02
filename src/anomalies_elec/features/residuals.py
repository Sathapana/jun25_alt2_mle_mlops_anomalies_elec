"""Étape 6 du prétraitement : extraction des résidus MSTL robustes, intervalles 99%,
flux d'erreurs parallèles (J-7 effectif, RTE, MSTL, dérivée Luminol) et lissage EWMA (Telemanom).

Usage CLI :
    uv run python -m anomalies_elec.features.residuals
    uv run python -m anomalies_elec.features.residuals --start-date 2022-01-01 --use-boxcox
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from anomalies_elec.config import AppConfig, load_config
from anomalies_elec.features.preprocess import (
    add_boxcox_target,
    read_processed_partitions,
    write_processed_partitions,
)

logger = logging.getLogger(__name__)

REPORT_FILE = "_residuals_report.json"


def inverse_boxcox(values: np.ndarray, lam: float) -> np.ndarray:
    """Transformée Box-Cox inverse ramenant une série stabilisée vers l'échelle physique (MW)."""
    arr = np.asarray(values, dtype=float)
    if abs(lam) <= 1e-12:
        return np.exp(arr)
    base = lam * arr + 1.0
    return np.where(base > 0.0, np.power(np.maximum(base, 1e-12), 1.0 / lam), np.nan)


def _fit_single_mstl_chunk(
    chunk_df: pd.DataFrame,
    season_lengths: list[int],
    freq: str,
    level: int,
    robust: bool,
    stl_jump: int,
    use_boxcox: bool,
    boxcox_lambda: float,
) -> pd.DataFrame:
    """Ajuste StatsForecast `MSTL` sur un bloc temporel contigu et retourne le DataFrame enrichi."""
    try:
        from statsforecast import StatsForecast
        from statsforecast.models import MSTL
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Le paquet optionnel 'statsforecast' est requis pour l'étape 6 (MSTL). "
            "Installez l'extra mlops avec : uv sync --extra mlops"
        ) from exc

    lo_col = f"mstl_lo_{level}"
    hi_col = f"mstl_hi_{level}"
    out_col = f"mstl_outside_{level}"

    out = chunk_df.copy()
    y_was_na = out["y"].isna()

    if use_boxcox:
        if "y_boxcox" not in out.columns:
            out = add_boxcox_target(out, lam=boxcox_lambda)
        sf_target = out["y_boxcox"].copy()
    else:
        sf_target = out["y"].copy()

    sf_df = pd.DataFrame({"unique_id": out["unique_id"], "ds": out["ds"], "y": sf_target})
    if sf_df["y"].isna().any():
        sf_df["y"] = sf_df.groupby("unique_id")["y"].transform(lambda s: s.interpolate(method="linear").bfill().ffill())

    eff_jump = max(1, min(int(stl_jump), max(1, len(sf_df) // 200)))
    stl_kwargs: dict[str, Any] | None = (
        {
            "robust": True,
            "seasonal_jump": eff_jump,
            "trend_jump": eff_jump,
            "low_pass_jump": eff_jump,
        }
        if robust
        else None
    )

    sf = StatsForecast(
        models=[MSTL(season_length=season_lengths, stl_kwargs=stl_kwargs)],
        freq=freq,
        n_jobs=1,
    )
    sf.forecast(df=sf_df, h=1, level=[level], fitted=True)
    fitted = sf.forecast_fitted_values().reset_index(drop=True)
    fitted["ds"] = pd.to_datetime(fitted["ds"], utc=True)

    sf_lo = f"MSTL-lo-{level}"
    sf_hi = f"MSTL-hi-{level}"
    merged = out.merge(
        fitted[["unique_id", "ds", "MSTL", sf_lo, sf_hi]],
        on=["unique_id", "ds"],
        how="left",
    )

    if use_boxcox:
        for col in ("MSTL", sf_lo, sf_hi):
            merged[col] = inverse_boxcox(merged[col].to_numpy(dtype=float), boxcox_lambda)

    merged["y_hat_mstl"] = pd.to_numeric(merged["MSTL"], errors="coerce").astype("float64")
    merged[lo_col] = pd.to_numeric(merged[sf_lo], errors="coerce").astype("float64")
    merged[hi_col] = pd.to_numeric(merged[sf_hi], errors="coerce").astype("float64")
    merged = merged.drop(columns=["MSTL", sf_lo, sf_hi])

    merged["residual_mstl"] = np.where(y_was_na, np.nan, merged["y"] - merged["y_hat_mstl"]).astype("float64")
    merged[out_col] = ((~y_was_na) & ((merged["y"] < merged[lo_col]) | (merged["y"] > merged[hi_col]))).astype(bool)
    return merged


def extract_mstl_components(
    df: pd.DataFrame,
    season_lengths: list[int] | None = None,
    freq: str = "30min",
    level: int = 99,
    robust: bool = True,
    stl_jump: int = 10,
    chunk_context_days: int = 35,
    use_boxcox: bool = False,
    boxcox_lambda: float = 0.19,
) -> pd.DataFrame:
    """Ajuste StatsForecast `MSTL` (robuste) et extrait `y_hat_mstl`, bornes à `level`% et `residual_mstl`.

    Sur des historiques multi-annuels (> 450 jours), le calcul est découpé en blocs annuels
    avec `chunk_context_days` jours de contexte préalable afin d'éviter l'explosion quadratique
    du LOESS robuste et de respecter la séparation temporelle (Concept Drift post-2022).
    """
    lo_col = f"mstl_lo_{level}"
    hi_col = f"mstl_hi_{level}"
    out_col = f"mstl_outside_{level}"

    if df.empty:
        out = df.copy()
        out["y_hat_mstl"] = pd.Series(dtype="float64")
        out[lo_col] = pd.Series(dtype="float64")
        out[hi_col] = pd.Series(dtype="float64")
        out[out_col] = pd.Series(dtype=bool)
        out["residual_mstl"] = pd.Series(dtype="float64")
        return out

    seasons = season_lengths or [48, 336]
    out = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
    out["ds"] = pd.to_datetime(out["ds"], utc=True)

    span_days = (out["ds"].max() - out["ds"].min()).total_seconds() / 86400.0
    if span_days <= 450.0:
        return _fit_single_mstl_chunk(
            out,
            season_lengths=seasons,
            freq=freq,
            level=level,
            robust=robust,
            stl_jump=stl_jump,
            use_boxcox=use_boxcox,
            boxcox_lambda=boxcox_lambda,
        )

    years = sorted(int(y) for y in out["ds"].dt.year.unique())
    # Regroupe une année de bord minuscule (< 7 jours, ex. 2011-12-31) avec l'année suivante
    year_ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    pending_start: pd.Timestamp | None = None
    for yr in years:
        yr_mask = out["ds"].dt.year == yr
        yr_start = out.loc[yr_mask, "ds"].min()
        yr_end = out.loc[yr_mask, "ds"].max()
        if pending_start is not None:
            yr_start = pending_start
            pending_start = None
        if int(yr_mask.sum()) < 48 * 7 and yr != years[-1]:
            pending_start = yr_start
            continue
        year_ranges.append((yr_start, yr_end))

    ctx_delta = pd.Timedelta(days=chunk_context_days)
    chunk_results: list[pd.DataFrame] = []
    for target_start, target_end in year_ranges:
        t0 = time.perf_counter()
        ctx_start = target_start - ctx_delta
        chunk_in = out.loc[(out["ds"] >= ctx_start) & (out["ds"] <= target_end)].reset_index(drop=True)
        chunk_fitted = _fit_single_mstl_chunk(
            chunk_in,
            season_lengths=seasons,
            freq=freq,
            level=level,
            robust=robust,
            stl_jump=stl_jump,
            use_boxcox=use_boxcox,
            boxcox_lambda=boxcox_lambda,
        )
        kept = chunk_fitted.loc[(chunk_fitted["ds"] >= target_start) & (chunk_fitted["ds"] <= target_end)]
        chunk_results.append(kept)
        logger.info(
            "MSTL chunk %s -> %s (%d rows) done in %.1fs",
            target_start.date(),
            target_end.date(),
            len(kept),
            time.perf_counter() - t0,
        )

    return pd.concat(chunk_results, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def compute_parallel_error_streams(
    df: pd.DataFrame,
    ewma_span: int = 2,
) -> pd.DataFrame:
    """Calcule les 4 flux d'erreurs parallèles (Étape 6) et leur lissage EWMA (Telemanom)."""
    err_cols = ("err_j7_effective", "err_rte", "err_mstl", "err_mstl_deriv")
    if df.empty:
        out = df.copy()
        for col in err_cols:
            out[col] = pd.Series(dtype="float64")
            out[f"ewma_{col}"] = pd.Series(dtype="float64")
        return out

    out = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()

    if "y_lag_effective_7d" in out.columns:
        out["err_j7_effective"] = (out["y"] - out["y_lag_effective_7d"]).abs().astype("float64")
    else:
        out["err_j7_effective"] = np.nan

    if "prevision_j" in out.columns and "prevision_j1" in out.columns:
        y_hat_rte = out["prevision_j"].combine_first(out["prevision_j1"])
        out["err_rte"] = (out["y"] - y_hat_rte).abs().astype("float64")
    else:
        out["err_rte"] = np.nan

    if "residual_mstl" not in out.columns:
        raise ValueError("La colonne `residual_mstl` est requise avant le calcul des flux d'erreurs.")

    out["err_mstl"] = out["residual_mstl"].abs().astype("float64")
    out["err_mstl_deriv"] = out.groupby("unique_id", group_keys=False)["residual_mstl"].diff().abs().astype("float64")

    span = max(1, int(ewma_span))
    for col in err_cols:
        out[f"ewma_{col}"] = (
            out.groupby("unique_id", group_keys=False)[col]
            .transform(lambda s: s.ewm(span=span, adjust=False).mean())
            .astype("float64")
        )

    return out


def build_residual_features(
    processed_df: pd.DataFrame,
    config: AppConfig | None = None,
    use_boxcox: bool | None = None,
) -> pd.DataFrame:
    """Enchaîne l'extraction MSTL et les 4 flux d'erreurs lissés EWMA sur la couche prétraitée."""
    cfg = config or load_config()
    prep = cfg.preprocessing
    boxcox_flag = prep.mstl_use_boxcox if use_boxcox is None else use_boxcox

    mstl_df = extract_mstl_components(
        processed_df,
        season_lengths=cfg.models.mstl_season_lengths,
        freq=prep.target_freq,
        level=cfg.models.prediction_interval_level,
        robust=prep.mstl_robust,
        stl_jump=prep.mstl_stl_jump,
        chunk_context_days=prep.mstl_chunk_context_days,
        use_boxcox=boxcox_flag,
        boxcox_lambda=prep.boxcox_lambda,
    )
    return compute_parallel_error_streams(mstl_df, ewma_span=cfg.models.ewma_span)


def _stream_stats(series: pd.Series) -> dict[str, float | int]:
    vals = series.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {"n": 0, "mae_mw": 0.0, "rmse_mw": 0.0, "p99_mw": 0.0, "excess_kurtosis": 0.0}
    return {
        "n": int(len(vals)),
        "mae_mw": round(float(np.mean(np.abs(vals))), 2),
        "rmse_mw": round(float(np.sqrt(np.mean(vals**2))), 2),
        "p99_mw": round(float(np.quantile(np.abs(vals), 0.99)), 2),
        "excess_kurtosis": round(float(stats.kurtosis(vals)), 2),
    }


def run_residual_extraction(
    config: AppConfig | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    use_boxcox: bool | None = None,
) -> dict[str, Any]:
    """Lit `level=national`, calcule les résidus MSTL + EWMA et écrit `level=national_residuals`."""
    cfg = config or load_config()
    prep = cfg.preprocessing
    in_root = Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / prep.level_subdir
    df = read_processed_partitions(in_root)
    if df.empty:
        raise FileNotFoundError(
            f"Aucune partition trouvée sous {in_root}. Exécuter d'abord `python -m anomalies_elec.features.preprocess`."
        )

    if start_date:
        df = df.loc[df["ds"] >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df.loc[df["ds"] <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
    df = df.reset_index(drop=True)

    t0 = time.perf_counter()
    res_df = build_residual_features(df, config=cfg, use_boxcox=use_boxcox)
    fit_seconds = round(time.perf_counter() - t0, 2)

    out_root = Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / prep.residuals_level_subdir
    written = write_processed_partitions(res_df, out_root)

    level = cfg.models.prediction_interval_level
    outside_col = f"mstl_outside_{level}"
    outside_count = int(res_df[outside_col].sum()) if outside_col in res_df.columns else 0
    boxcox_flag = prep.mstl_use_boxcox if use_boxcox is None else use_boxcox

    report: dict[str, Any] = {
        "rows": int(len(res_df)),
        "start_ds": res_df["ds"].min().isoformat() if not res_df.empty else None,
        "end_ds": res_df["ds"].max().isoformat() if not res_df.empty else None,
        "fit_seconds": fit_seconds,
        "robust": prep.mstl_robust,
        "stl_jump": prep.mstl_stl_jump,
        "chunk_context_days": prep.mstl_chunk_context_days,
        "use_boxcox": boxcox_flag,
        "level": level,
        "ewma_span": cfg.models.ewma_span,
        "mstl_outside_count": outside_count,
        "mstl_outside_pct": round(100.0 * outside_count / max(len(res_df), 1), 3),
        "streams": {
            "residual_mstl": _stream_stats(res_df["residual_mstl"]),
            "err_j7_effective": _stream_stats(res_df["err_j7_effective"]),
            "err_rte": _stream_stats(res_df["err_rte"]),
            "err_mstl_deriv": _stream_stats(res_df["err_mstl_deriv"]),
            "ewma_err_mstl": _stream_stats(res_df["ewma_err_mstl"]),
        },
        "partitions_written": len(written),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / REPORT_FILE).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Étape 6 : Extraction des résidus MSTL et flux EWMA.")
    parser.add_argument("--config", default=None, help="Chemin vers le fichier YAML de configuration")
    parser.add_argument("--start-date", default=None, help="Date de début UTC (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Date de fin UTC (YYYY-MM-DD)")
    parser.add_argument(
        "--use-boxcox",
        action="store_true",
        default=None,
        help="Ajuster MSTL sur y_boxcox puis inverser les intervalles vers MW",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config) if args.config else load_config()
    report = run_residual_extraction(
        config=cfg,
        start_date=args.start_date,
        end_date=args.end_date,
        use_boxcox=args.use_boxcox,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
