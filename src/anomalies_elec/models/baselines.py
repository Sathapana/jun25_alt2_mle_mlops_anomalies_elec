"""Baselines documentées du Niveau 1 et benchmark CLI :
1. Écart à la même heure du même jour de la semaine précédente (J-7 strict ou calendaire).
2. Écart à la prévision publiée par RTE (auto J -> J-1, J seul, ou J-1 seul).

Usage CLI :
    uv run python -m anomalies_elec.models.baselines
    uv run python -m anomalies_elec.models.baselines --start-date 2022-01-01
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from anomalies_elec.config import AppConfig, load_config, load_reference_events

logger = logging.getLogger(__name__)

ForecastSource = Literal["auto", "j", "j1"]
_REQUIRED_COLUMNS = ("unique_id", "ds", "y")
REPORT_FILE = "_baselines_report.json"


def _validate_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in _REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes requises manquantes pour la baseline : {missing}")


def count_anomaly_episodes(is_anomaly: pd.Series | np.ndarray) -> int:
    """Compte le nombre d'épisodes contigus d'anomalies (séquences `True`)."""
    flags = np.asarray(is_anomaly, dtype=bool)
    if flags.size == 0:
        return 0
    padded = np.concatenate(([False], flags, [False]))
    return int(np.sum(padded[1:] & ~padded[:-1]))


class WeeklyLagBaseline:
    """Baseline 1 : Prédiction par persistance hebdomadaire (J-7, soit 336 pas de 30 min).

    En mode `calendar_aware=True` (défaut), réutilise `y_lag_effective_7d` ou le régime
    `(day_of_week_effective, local_slot)` afin de comparer les jours fériés et ponts à des
    jours de repos comparables. L'amorçage (7 premiers jours) reste `NaN` de façon causale,
    sauf si `fallback_to_expanding_median=True`.
    """

    def __init__(
        self,
        lag_steps: int = 336,
        calendar_aware: bool = True,
        fallback_to_expanding_median: bool = False,
    ) -> None:
        if lag_steps < 1:
            raise ValueError(f"`lag_steps` doit être >= 1, reçu : {lag_steps}")
        self.lag_steps = int(lag_steps)
        self.calendar_aware = bool(calendar_aware)
        self.fallback_to_expanding_median = bool(fallback_to_expanding_median)
        self.name = "baseline_j7" if self.calendar_aware else "baseline_j7_strict"

    def compute_residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            out = df.copy()
            out["y_hat"] = pd.Series(dtype="float64")
            out["residual"] = pd.Series(dtype="float64")
            out["detector_name"] = pd.Series(dtype=object)
            return out

        _validate_required_columns(df)
        out = df.sort_values(["unique_id", "ds"]).copy()
        y_num = pd.to_numeric(out["y"], errors="coerce").astype("float64")

        if self.calendar_aware:
            if "y_lag_effective_7d" in out.columns:
                y_hat = pd.to_numeric(out["y_lag_effective_7d"], errors="coerce")
            elif {"day_of_week_effective", "local_slot"}.issubset(out.columns):
                y_hat = (
                    out.assign(_y_num=y_num)
                    .groupby(["unique_id", "day_of_week_effective", "local_slot"])["_y_num"]
                    .shift(1)
                )
            else:
                y_hat = out.assign(_y_num=y_num).groupby("unique_id")["_y_num"].shift(self.lag_steps)
        else:
            y_hat = out.assign(_y_num=y_num).groupby("unique_id")["_y_num"].shift(self.lag_steps)

        if self.fallback_to_expanding_median:
            prior_median = (
                out.assign(_y_num=y_num)
                .groupby("unique_id")["_y_num"]
                .transform(lambda s: s.shift(1).expanding(min_periods=1).median())
            )
            y_hat = y_hat.fillna(prior_median)

        out["y_hat"] = pd.to_numeric(y_hat, errors="coerce").astype("float64")
        out["residual"] = (y_num - out["y_hat"]).astype("float64")
        out["detector_name"] = self.name
        return out


def _classify_forecast_series(
    series: pd.Series,
    unique_ids: pd.Series,
    min_mw: float | None,
    max_mw: float | None,
    ramp_min_steps: int,
    ramp_tol_mw: float,
) -> tuple[pd.Series, pd.Series]:
    """Valide une série de prévision RTE de façon strictement causale (bornes + rampe linéaire)."""
    x = pd.to_numeric(series, errors="coerce").astype("float64")
    is_missing = x.isna()

    is_oob = pd.Series(False, index=x.index, dtype=bool)
    if min_mw is not None:
        is_oob = is_oob | (x.notna() & (x < min_mw))
    if max_mw is not None:
        is_oob = is_oob | (x.notna() & (x > max_mw))

    is_ramp = pd.Series(False, index=x.index, dtype=bool)
    if ramp_min_steps >= 2:
        for _, idx in x.groupby(unique_ids, sort=False).groups.items():
            sub_x = x.loc[idx]
            sub_oob = is_oob.loc[idx]
            d1 = sub_x.diff()
            d2 = d1.diff().abs()
            is_lin = sub_x.notna() & (~sub_oob) & (d1.abs() > 0.0) & (d2 <= ramp_tol_mw)
            causal_run = is_lin.astype(int).groupby((~is_lin).cumsum()).cumsum()
            is_ramp.loc[idx] = is_lin & (causal_run >= ramp_min_steps)

    status = pd.Series("OK", index=x.index, dtype=object)
    status = status.where(~is_ramp, "INVALID_LINEAR_RAMP")
    status = status.where(~is_oob, "INVALID_BOUNDS")
    status = status.where(~is_missing, "MISSING")

    clean = x.mask(is_oob | is_ramp, np.nan)
    return clean, status


class RTEForecastBaseline:
    """Baseline 2 : Écart entre la consommation réalisée et la prévision officielle RTE.

    N'effectue jamais de `.fillna(y)` silencieux : en l'absence de prévision valide, `y_hat` et
    `residual` restent `NaN` et `forecast_source_used` vaut `"missing"`. Lorsque
    `sanitize_forecasts=True`, les prévisions hors bornes physiques (ex. 0 MW) ou figées sur une
    rampe linéaire constante (interpolation archivée) sont écartées de manière strictement causale.
    """

    def __init__(
        self,
        forecast_source: ForecastSource = "auto",
        sanitize_forecasts: bool = True,
        min_forecast_mw: float | None = 15000.0,
        max_forecast_mw: float | None = 120000.0,
        linear_ramp_min_steps: int = 6,
        linear_ramp_tol_mw: float = 1.5,
    ) -> None:
        if forecast_source not in ("auto", "j", "j1"):
            raise ValueError(f"`forecast_source` invalide : {forecast_source!r}. Attendu : 'auto', 'j' ou 'j1'.")
        if linear_ramp_min_steps < 2:
            raise ValueError(f"`linear_ramp_min_steps` doit être >= 2, reçu : {linear_ramp_min_steps}")
        self.forecast_source: ForecastSource = forecast_source
        self.sanitize_forecasts = bool(sanitize_forecasts)
        self.min_forecast_mw = min_forecast_mw
        self.max_forecast_mw = max_forecast_mw
        self.linear_ramp_min_steps = int(linear_ramp_min_steps)
        self.linear_ramp_tol_mw = float(linear_ramp_tol_mw)
        self.name = "baseline_rte" if forecast_source == "auto" else f"baseline_rte_{forecast_source}"

    def compute_residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            out = df.copy()
            out["y_hat"] = pd.Series(dtype="float64")
            out["residual"] = pd.Series(dtype="float64")
            out["forecast_source_used"] = pd.Series(dtype=object)
            out["forecast_quality_flag"] = pd.Series(dtype=object)
            out["detector_name"] = pd.Series(dtype=object)
            return out

        _validate_required_columns(df)
        out = df.sort_values(["unique_id", "ds"]).copy()
        y_num = pd.to_numeric(out["y"], errors="coerce").astype("float64")

        prev_j = (
            pd.to_numeric(out["prevision_j"], errors="coerce").astype("float64")
            if "prevision_j" in out.columns
            else pd.Series(np.nan, index=out.index, dtype="float64")
        )
        prev_j1 = (
            pd.to_numeric(out["prevision_j1"], errors="coerce").astype("float64")
            if "prevision_j1" in out.columns
            else pd.Series(np.nan, index=out.index, dtype="float64")
        )

        if self.sanitize_forecasts:
            j_clean, j_status = _classify_forecast_series(
                prev_j,
                out["unique_id"],
                self.min_forecast_mw,
                self.max_forecast_mw,
                self.linear_ramp_min_steps,
                self.linear_ramp_tol_mw,
            )
            j1_clean, j1_status = _classify_forecast_series(
                prev_j1,
                out["unique_id"],
                self.min_forecast_mw,
                self.max_forecast_mw,
                self.linear_ramp_min_steps,
                self.linear_ramp_tol_mw,
            )
        else:
            j_clean = prev_j
            j_status = pd.Series(np.where(prev_j.notna(), "OK", "MISSING"), index=out.index, dtype=object)
            j1_clean = prev_j1
            j1_status = pd.Series(np.where(prev_j1.notna(), "OK", "MISSING"), index=out.index, dtype=object)

        if self.forecast_source == "auto":
            y_hat = j_clean.combine_first(j1_clean)
            source = np.where(
                j_clean.notna(),
                "prevision_j",
                np.where(j1_clean.notna(), "prevision_j1", "missing"),
            )
            j_invalid = j_status.isin(["INVALID_BOUNDS", "INVALID_LINEAR_RAMP"])
            j1_invalid = j1_status.isin(["INVALID_BOUNDS", "INVALID_LINEAR_RAMP"])
            quality = np.where(
                j_clean.notna(),
                "OK",
                np.where(
                    j1_clean.notna(),
                    np.where(j_invalid, "FALLBACK_INVALID_J", "OK"),
                    np.where(j_invalid, j_status, np.where(j1_invalid, j1_status, "MISSING")),
                ),
            )
        elif self.forecast_source == "j":
            y_hat = j_clean
            source = np.where(j_clean.notna(), "prevision_j", "missing")
            quality = j_status
        else:
            y_hat = j1_clean
            source = np.where(j1_clean.notna(), "prevision_j1", "missing")
            quality = j1_status

        out["y_hat"] = y_hat.astype("float64")
        out["residual"] = (y_num - out["y_hat"]).astype("float64")
        out["forecast_source_used"] = source
        out["forecast_quality_flag"] = quality
        out["detector_name"] = self.name
        return out


def _span_weeks(scored_df: pd.DataFrame, freq: str) -> float:
    if scored_df.empty:
        return 0.0
    if "ds" in scored_df.columns and len(scored_df) > 1:
        ds = pd.to_datetime(scored_df["ds"], utc=True)
        span_sec = (ds.max() - ds.min()).total_seconds()
        if span_sec > 0:
            return span_sec / (7.0 * 86400.0)
    step_sec = pd.to_timedelta(freq).total_seconds()
    return (len(scored_df) * step_sec) / (7.0 * 86400.0)


def summarize_baseline_metrics(scored_df: pd.DataFrame, freq: str = "30min") -> dict[str, Any]:
    """Calcule les métriques de résidus et de détection d'un DataFrame scoré."""
    n_total = int(len(scored_df))
    if n_total == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_missing": 0,
            "mae_mw": 0.0,
            "rmse_mw": 0.0,
            "bias_mw": 0.0,
            "p95_mw": 0.0,
            "p99_mw": 0.0,
            "excess_kurtosis": 0.0,
            "special_days_mae_mw": None,
            "threshold_eps": 0.0,
            "num_anomaly_points": 0,
            "num_alert_episodes": 0,
            "alert_episodes_per_week": 0.0,
            "anomaly_points_per_week": 0.0,
        }

    res_series = pd.to_numeric(scored_df["residual"], errors="coerce")
    valid_mask = res_series.notna()
    vals = res_series.loc[valid_mask].to_numpy(dtype=float)
    n_valid = int(len(vals))
    n_missing = n_total - n_valid

    if n_valid > 0:
        abs_vals = np.abs(vals)
        mae = round(float(np.mean(abs_vals)), 2)
        rmse = round(float(np.sqrt(np.mean(vals**2))), 2)
        bias = round(float(np.mean(vals)), 2)
        p95 = round(float(np.quantile(abs_vals, 0.95)), 2)
        p99 = round(float(np.quantile(abs_vals, 0.99)), 2)
        kurt = round(float(stats.kurtosis(vals)), 2) if n_valid >= 4 and float(np.std(vals)) > 1e-12 else 0.0
    else:
        mae = rmse = bias = p95 = p99 = kurt = 0.0

    special_mae: float | None = None
    if {"is_holiday_fr", "is_bridge_day"}.issubset(scored_df.columns):
        special_mask = (
            scored_df["is_holiday_fr"].fillna(False) | scored_df["is_bridge_day"].fillna(False)
        ) & valid_mask
        if special_mask.any():
            special_mae = round(float(res_series.loc[special_mask].abs().mean()), 2)

    anom_flags = (
        scored_df["is_anomaly"].fillna(False).to_numpy(dtype=bool)
        if "is_anomaly" in scored_df.columns
        else np.zeros(n_total, dtype=bool)
    )
    num_anom_points = int(np.sum(anom_flags))
    num_episodes = count_anomaly_episodes(anom_flags)
    weeks = _span_weeks(scored_df, freq=freq)

    eps = (
        round(float(scored_df["threshold_eps"].iloc[0]), 2)
        if "threshold_eps" in scored_df.columns and not scored_df.empty
        else 0.0
    )

    summary: dict[str, Any] = {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_missing": n_missing,
        "mae_mw": mae,
        "rmse_mw": rmse,
        "bias_mw": bias,
        "p95_mw": p95,
        "p99_mw": p99,
        "excess_kurtosis": kurt,
        "special_days_mae_mw": special_mae,
        "threshold_eps": eps,
        "num_anomaly_points": num_anom_points,
        "num_alert_episodes": num_episodes,
        "alert_episodes_per_week": round(num_episodes / weeks, 3) if weeks > 0 else 0.0,
        "anomaly_points_per_week": round(num_anom_points / weeks, 3) if weeks > 0 else 0.0,
    }
    if "forecast_source_used" in scored_df.columns:
        counts = scored_df["forecast_source_used"].value_counts().to_dict()
        summary["forecast_source_counts"] = {str(k): int(v) for k, v in counts.items()}
    if "forecast_quality_flag" in scored_df.columns:
        q_counts = scored_df["forecast_quality_flag"].value_counts().to_dict()
        summary["forecast_quality_counts"] = {str(k): int(v) for k, v in q_counts.items()}

    return summary


def evaluate_reference_events(
    scored_df: pd.DataFrame,
    events: list[dict[str, Any]],
    timezone: str = "Europe/Paris",
) -> list[dict[str, Any]]:
    """Évalue les résidus et alertes sur chaque fenêtre de `configs/reference_events.yaml`.

    Les dates du catalogue sont des jours locaux (bornes incluses) : la fenêtre va de minuit local du
    premier jour à minuit local du lendemain du dernier jour (exclu), convertis en UTC pour filtrer `ds`.
    """
    if scored_df.empty or not events:
        return []

    ds = pd.to_datetime(scored_df["ds"], utc=True)
    results: list[dict[str, Any]] = []
    for ev in events:
        start_ts = pd.Timestamp(ev["start_date"]).tz_localize(timezone).tz_convert("UTC")
        end_ts = (pd.Timestamp(ev["end_date"]) + pd.Timedelta(days=1)).tz_localize(timezone).tz_convert("UTC")
        window = scored_df.loc[(ds >= start_ts) & (ds < end_ts)]

        res_valid = (
            pd.to_numeric(window["residual"], errors="coerce").dropna() if not window.empty else pd.Series(dtype=float)
        )
        anom = (
            window["is_anomaly"].fillna(False).to_numpy(dtype=bool)
            if "is_anomaly" in window.columns
            else np.zeros(len(window), dtype=bool)
        )

        results.append(
            {
                "id": ev["id"],
                "name": ev["name"],
                "category": ev["category"],
                "start_date": ev["start_date"],
                "end_date": ev["end_date"],
                "rows": int(len(window)),
                "valid_rows": int(len(res_valid)),
                "mae_mw": round(float(res_valid.abs().mean()), 2) if not res_valid.empty else None,
                "max_abs_residual_mw": round(float(res_valid.abs().max()), 2) if not res_valid.empty else None,
                "anomaly_points": int(np.sum(anom)),
                "alert_episodes": count_anomaly_episodes(anom),
                "expected_behavior": ev.get("expected_behavior", ""),
            }
        )
    return results


def _evaluate_variants_on_slice(
    df: pd.DataFrame,
    variants: tuple[str, ...],
    cfg: AppConfig,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    from anomalies_elec.pipelines.train_flow import evaluate_detector

    metrics_by_variant: dict[str, Any] = {}
    scored_by_variant: dict[str, pd.DataFrame] = {}
    for variant in variants:
        t0 = time.perf_counter()
        scored_df, _ = evaluate_detector(df, detector_type=variant, config=cfg)
        summary = summarize_baseline_metrics(scored_df, freq=cfg.project.freq)
        summary["runtime_seconds"] = round(time.perf_counter() - t0, 3)
        metrics_by_variant[variant] = summary
        scored_by_variant[variant] = scored_df
    return metrics_by_variant, scored_by_variant


def run_baselines_benchmark(
    config: AppConfig | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Exécute le benchmark comparatif des 4 variantes de baselines sur `level=national`."""
    from anomalies_elec.features.preprocess import read_processed_partitions

    cfg = config or load_config()
    in_root = Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / cfg.preprocessing.level_subdir
    df = read_processed_partitions(in_root)
    if df.empty:
        raise FileNotFoundError(
            f"Aucune partition trouvée sous {in_root}. Exécuter d'abord `python -m anomalies_elec.features.preprocess`."
        )

    df["ds"] = pd.to_datetime(df["ds"], utc=True)
    if start_date:
        df = df.loc[df["ds"] >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df.loc[df["ds"] <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
    df = df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    variants = ("baseline_j7_strict", "baseline_j7", "baseline_rte", "baseline_rte_j1")
    full_metrics, full_scored = _evaluate_variants_on_slice(df, variants=variants, cfg=cfg)

    events = load_reference_events()
    ref_events_report = {
        variant: evaluate_reference_events(scored_df, events, timezone=cfg.project.timezone)
        for variant, scored_df in full_scored.items()
    }

    report: dict[str, Any] = {
        "rows": int(len(df)),
        "start_ds": df["ds"].min().isoformat() if not df.empty else None,
        "end_ds": df["ds"].max().isoformat() if not df.empty else None,
        "freq": cfg.project.freq,
        "alert_budget_per_week": cfg.models.alert_budget_per_week,
        "slices": {
            "full_history": full_metrics,
        },
        "reference_events": ref_events_report,
    }

    post_2022_cutoff = pd.Timestamp("2022-01-01", tz="UTC")
    if not start_date or pd.Timestamp(start_date, tz="UTC") < post_2022_cutoff:
        df_post = df.loc[df["ds"] >= post_2022_cutoff].reset_index(drop=True)
        if not df_post.empty:
            post_metrics, _ = _evaluate_variants_on_slice(df_post, variants=variants, cfg=cfg)
            report["slices"]["post_2022"] = post_metrics

    target_path = output_path or (Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / "baselines" / REPORT_FILE)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Niveau 1 : baselines J-7 et prévision RTE.")
    parser.add_argument("--config", default=None, help="Chemin vers le fichier YAML de configuration")
    parser.add_argument("--start-date", default=None, help="Date de début UTC (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Date de fin UTC (YYYY-MM-DD)")
    parser.add_argument("--output", default=None, help="Chemin de sortie du rapport JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config) if args.config else load_config()
    out_path = Path(args.output) if args.output else None
    report = run_baselines_benchmark(
        config=cfg,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=out_path,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
