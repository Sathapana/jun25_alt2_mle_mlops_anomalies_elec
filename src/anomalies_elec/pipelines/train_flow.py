"""Pipeline d'entraînement et d'évaluation avec journalisation MLflow optionnelle."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from anomalies_elec.config import AppConfig, load_config
from anomalies_elec.models.baselines import (
    RTEForecastBaseline,
    WeeklyLagBaseline,
    count_anomaly_episodes,
)
from anomalies_elec.models.deseasonalize import MultiSeasonalDeseasonalizer
from anomalies_elec.models.expected_consumption import ExpectedConsumptionModel
from anomalies_elec.models.expected_consumption import artifact_path as expected_model_artifact_path
from anomalies_elec.models.thresholding import DynamicThresholdDetector


def evaluate_detector(
    df: pd.DataFrame,
    detector_type: str = "mstl",
    config: AppConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exécute un détecteur ('baseline_j7', 'baseline_j7_strict', 'baseline_rte',
    'baseline_rte_j', 'baseline_rte_j1', 'expected_model', 'mstl') et calcule les métriques.
    """
    cfg = config or load_config()

    if detector_type == "baseline_j7":
        model = WeeklyLagBaseline(
            lag_steps=cfg.models.weekly_lag_steps,
            calendar_aware=cfg.models.weekly_lag_calendar_aware,
            fallback_to_expanding_median=cfg.models.weekly_lag_fallback_expanding_median,
        )
    elif detector_type == "baseline_j7_strict":
        model = WeeklyLagBaseline(
            lag_steps=cfg.models.weekly_lag_steps,
            calendar_aware=False,
            fallback_to_expanding_median=cfg.models.weekly_lag_fallback_expanding_median,
        )
    elif detector_type == "baseline_rte":
        model = RTEForecastBaseline(
            forecast_source=cfg.models.rte_forecast_source,
            sanitize_forecasts=cfg.models.rte_sanitize_forecasts,
            min_forecast_mw=cfg.models.rte_min_forecast_mw,
            max_forecast_mw=cfg.models.rte_max_forecast_mw,
            linear_ramp_min_steps=cfg.models.rte_linear_ramp_min_steps,
            linear_ramp_tol_mw=cfg.models.rte_linear_ramp_tol_mw,
        )
    elif detector_type == "baseline_rte_j":
        model = RTEForecastBaseline(
            forecast_source="j",
            sanitize_forecasts=cfg.models.rte_sanitize_forecasts,
            min_forecast_mw=cfg.models.rte_min_forecast_mw,
            max_forecast_mw=cfg.models.rte_max_forecast_mw,
            linear_ramp_min_steps=cfg.models.rte_linear_ramp_min_steps,
            linear_ramp_tol_mw=cfg.models.rte_linear_ramp_tol_mw,
        )
    elif detector_type == "baseline_rte_j1":
        model = RTEForecastBaseline(
            forecast_source="j1",
            sanitize_forecasts=cfg.models.rte_sanitize_forecasts,
            min_forecast_mw=cfg.models.rte_min_forecast_mw,
            max_forecast_mw=cfg.models.rte_max_forecast_mw,
            linear_ramp_min_steps=cfg.models.rte_linear_ramp_min_steps,
            linear_ramp_tol_mw=cfg.models.rte_linear_ramp_tol_mw,
        )
    elif detector_type == "expected_model":
        # Modèle entraîné au préalable (SCRUM-22) : `python -m anomalies_elec.models.expected_consumption`
        model = ExpectedConsumptionModel.load(expected_model_artifact_path(cfg))
    else:
        model = MultiSeasonalDeseasonalizer(
            season_lengths=cfg.models.mstl_season_lengths,
            freq=cfg.project.freq,
        )

    res_df = model.compute_residuals(df)
    thresh = DynamicThresholdDetector(
        ewma_span=cfg.models.ewma_span,
        z_min=cfg.models.z_search_min,
        z_max=cfg.models.z_search_max,
        z_steps=cfg.models.z_search_steps,
        pruning_p=cfg.models.pruning_min_decrease_p,
    )
    scored_df = thresh.detect(res_df)

    n_total = int(len(scored_df))
    valid_res = (
        pd.to_numeric(scored_df["residual"], errors="coerce").dropna()
        if "residual" in scored_df.columns
        else pd.Series(dtype=float)
    )
    n_valid = int(len(valid_res))
    n_anomalies = int(scored_df["is_anomaly"].sum()) if "is_anomaly" in scored_df.columns else 0
    num_episodes = (
        count_anomaly_episodes(scored_df["is_anomaly"]) if "is_anomaly" in scored_df.columns and n_total > 0 else 0
    )

    mae = float(valid_res.abs().mean()) if n_valid > 0 else 0.0
    rmse = float(np.sqrt(np.mean(valid_res.to_numpy(dtype=float) ** 2))) if n_valid > 0 else 0.0
    bias = float(valid_res.mean()) if n_valid > 0 else 0.0

    weeks = 0.0
    if n_total > 1 and "ds" in scored_df.columns:
        ds = pd.to_datetime(scored_df["ds"], utc=True)
        span_sec = (ds.max() - ds.min()).total_seconds()
        if span_sec > 0:
            weeks = span_sec / (7.0 * 86400.0)

    metrics: dict[str, Any] = {
        "detector": detector_type,
        "num_points": n_total,
        "valid_points": n_valid,
        "missing_residual_points": n_total - n_valid,
        "num_anomalies": n_anomalies,
        "num_alert_episodes": num_episodes,
        "alert_episodes_per_week": round(num_episodes / weeks, 3) if weeks > 0 else 0.0,
        "residual_mae_mw": round(mae, 2),
        "residual_rmse_mw": round(rmse, 2),
        "residual_bias_mw": round(bias, 2),
        "threshold_eps": float(scored_df["threshold_eps"].iloc[0]) if not scored_df.empty else 0.0,
    }
    return scored_df, metrics
