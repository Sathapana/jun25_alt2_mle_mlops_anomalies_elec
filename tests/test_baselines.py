"""Tests unitaires complets pour les baselines Niveau 1 (SCRUM-17)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalies_elec.config import AppConfig, StorageConfig
from anomalies_elec.models.baselines import (
    RTEForecastBaseline,
    WeeklyLagBaseline,
    count_anomaly_episodes,
    evaluate_reference_events,
    summarize_baseline_metrics,
)
from anomalies_elec.models.thresholding import DynamicThresholdDetector
from anomalies_elec.pipelines.detect_flow import run_detection_pipeline
from anomalies_elec.pipelines.train_flow import evaluate_detector
from anomalies_elec.storage.base import get_store


def _make_30min_series(
    days: int = 21,
    unique_id: str = "FR",
    start: str = "2025-01-06 00:00:00",
    holiday_day_index: int | None = None,
) -> pd.DataFrame:
    """Construit une série synthétique au pas de 30 min avec cycle journalier et creux férié optionnel."""
    n_points = 48 * days
    ds = pd.date_range(start, periods=n_points, freq="30min", tz="UTC")
    slot = np.arange(n_points) % 48
    day_idx = np.arange(n_points) // 48
    dow = (ds.tz_convert("Europe/Paris").day_of_week).to_numpy()

    base = 55000.0 + 7000.0 * np.sin(2.0 * np.pi * slot / 48.0)
    # Les week-ends sont ~6 000 MW plus bas que les jours ouvrés
    is_weekend = dow >= 5
    y = np.where(is_weekend, base - 6000.0, base)

    is_holiday = np.zeros(n_points, dtype=bool)
    if holiday_day_index is not None:
        is_holiday = day_idx == holiday_day_index
        # Un jour férié en semaine suit le régime dimanche (-6 000 MW)
        y = np.where(is_holiday, base - 6000.0, y)

    day_of_week_effective = np.where(is_holiday, 6, dow)
    return pd.DataFrame(
        {
            "unique_id": unique_id,
            "ds": ds,
            "y": y.astype(float),
            "is_holiday_fr": is_holiday,
            "is_bridge_day": np.zeros(n_points, dtype=bool),
            "day_of_week_effective": day_of_week_effective.astype("int32"),
            "local_slot": slot.astype("int32"),
            "quality_flag": "OK",
        }
    )


def test_weekly_lag_defaults_and_validation() -> None:
    baseline = WeeklyLagBaseline()
    assert baseline.lag_steps == 336
    assert baseline.calendar_aware is True
    assert baseline.fallback_to_expanding_median is False
    assert baseline.name == "baseline_j7"

    strict = WeeklyLagBaseline(calendar_aware=False)
    assert strict.name == "baseline_j7_strict"

    with pytest.raises(ValueError, match="lag_steps"):
        WeeklyLagBaseline(lag_steps=0)

    with pytest.raises(ValueError, match="Colonnes requises"):
        baseline.compute_residuals(pd.DataFrame({"unique_id": ["FR"], "ds": ["2025-01-01"]}))


def test_weekly_lag_strict_is_causal_with_no_future_leakage() -> None:
    df = _make_30min_series(days=10)
    baseline = WeeklyLagBaseline(lag_steps=336, calendar_aware=False)
    res_orig = baseline.compute_residuals(df)

    # Warm-up de 7 jours (336 pas) strictement NaN
    assert res_orig["y_hat"].iloc[:336].isna().all()
    assert res_orig["residual"].iloc[:336].isna().all()
    assert not res_orig["residual"].iloc[336:].isna().any()

    # Vérifie que y_hat[t] == y[t - 336]
    np.testing.assert_allclose(res_orig["y_hat"].iloc[336:].to_numpy(), df["y"].iloc[:-336].to_numpy())

    # Mutation du futur : ne doit pas altérer les prédictions passées
    df_mut = df.copy()
    df_mut.loc[400:, "y"] += 25000.0
    res_mut = baseline.compute_residuals(df_mut)
    pd.testing.assert_series_equal(res_orig["y_hat"].iloc[:400], res_mut["y_hat"].iloc[:400])


def test_weekly_lag_calendar_aware_uses_precomputed_or_effective_regime() -> None:
    # Jour 15 (mercredi) est un jour férié en semaine
    df = _make_30min_series(days=21, holiday_day_index=15)

    strict_res = WeeklyLagBaseline(lag_steps=336, calendar_aware=False).compute_residuals(df)
    cal_res = WeeklyLagBaseline(lag_steps=336, calendar_aware=True).compute_residuals(df)

    holiday_mask = df["is_holiday_fr"]
    strict_holiday_mae = float(strict_res.loc[holiday_mask, "residual"].abs().mean())
    cal_holiday_mae = float(cal_res.loc[holiday_mask, "residual"].abs().mean())

    # En mode strict, le férié est comparé au mercredi ouvré précédent (~6 000 MW d'écart)
    assert strict_holiday_mae > 5000.0
    # En mode calendaire, il est comparé au dimanche précédent (0 MW d'écart sur cette série synthétique)
    assert cal_holiday_mae == pytest.approx(0.0)

    # Si `y_lag_effective_7d` est déjà fourni, il est prioritaire
    df_pre = df.copy()
    df_pre["y_lag_effective_7d"] = df_pre["y"] - 123.0
    pre_res = WeeklyLagBaseline(calendar_aware=True).compute_residuals(df_pre)
    np.testing.assert_allclose(pre_res["residual"].to_numpy(), 123.0)

    # Sans colonnes calendaires, repli propre sur lag_steps
    df_nocal = df[["unique_id", "ds", "y"]].copy()
    nocal_res = WeeklyLagBaseline(lag_steps=336, calendar_aware=True).compute_residuals(df_nocal)
    assert nocal_res["y_hat"].iloc[:336].isna().all()
    np.testing.assert_allclose(nocal_res["y_hat"].iloc[336:].to_numpy(), df_nocal["y"].iloc[:-336].to_numpy())


def test_weekly_lag_causal_expanding_median_fallback() -> None:
    df = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": pd.date_range("2025-01-01", periods=6, freq="30min", tz="UTC"),
            "y": [10.0, 20.0, 30.0, 40.0, 1000.0, 2000.0],
        }
    )
    baseline = WeeklyLagBaseline(lag_steps=10, calendar_aware=False, fallback_to_expanding_median=True)
    res = baseline.compute_residuals(df)

    # t=0 n'a aucun historique -> NaN (pas de fuite vers soi-même)
    assert pd.isna(res.loc[0, "y_hat"])
    # t=1..3 voient uniquement [0..t-1] -> pas de fuite des pics 1000/2000 aux indices 4..5
    assert res.loc[1, "y_hat"] == pytest.approx(10.0)
    assert res.loc[2, "y_hat"] == pytest.approx(15.0)
    assert res.loc[3, "y_hat"] == pytest.approx(20.0)


def test_weekly_lag_isolates_multiple_unique_ids_and_empty_df() -> None:
    df_fr = _make_30min_series(days=8, unique_id="FR")
    df_11 = _make_30min_series(days=8, unique_id="11")
    df_11["y"] += 10000.0
    combined = pd.concat([df_fr, df_11], ignore_index=True)

    res = WeeklyLagBaseline(lag_steps=336, calendar_aware=False).compute_residuals(combined)
    for uid in ("FR", "11"):
        sub = res.loc[res["unique_id"] == uid]
        assert sub["y_hat"].iloc[:336].isna().all()
        assert float(sub["residual"].iloc[336:].abs().max()) < 1e-9

    empty_res = WeeklyLagBaseline().compute_residuals(combined.iloc[0:0])
    assert empty_res.empty
    assert {"y_hat", "residual", "detector_name"}.issubset(empty_res.columns)


def test_rte_forecast_baseline_sources_missing_and_bias() -> None:
    ds = pd.date_range("2025-02-01", periods=5, freq="30min", tz="UTC")
    df = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": ds,
            "y": [60500.0, 61000.0, 62000.0, 63000.0, 64000.0],
            "prevision_j": [60000.0, np.nan, np.nan, 62500.0, np.nan],
            "prevision_j1": [59500.0, 60400.0, np.nan, np.nan, 63200.0],
        }
    )

    auto_res = RTEForecastBaseline(forecast_source="auto").compute_residuals(df)
    assert auto_res["detector_name"].iloc[0] == "baseline_rte"
    assert auto_res["forecast_source_used"].tolist() == [
        "prevision_j",
        "prevision_j1",
        "missing",
        "prevision_j",
        "prevision_j1",
    ]
    # Jamais de fillna(y) : l'index 2 sans prévision reste NaN
    assert pd.isna(auto_res.loc[2, "y_hat"])
    assert pd.isna(auto_res.loc[2, "residual"])
    # Le biais brut est conservé (+500, +600, NaN, +500, +800)
    assert auto_res.loc[0, "residual"] == pytest.approx(500.0)
    assert auto_res.loc[1, "residual"] == pytest.approx(600.0)

    j_res = RTEForecastBaseline(forecast_source="j").compute_residuals(df)
    assert j_res["detector_name"].iloc[0] == "baseline_rte_j"
    assert j_res["residual"].notna().sum() == 2

    j1_res = RTEForecastBaseline(forecast_source="j1").compute_residuals(df)
    assert j1_res["detector_name"].iloc[0] == "baseline_rte_j1"
    assert j1_res["residual"].notna().sum() == 3

    # Colonnes de prévision absentes -> pas de KeyError, tout en NaN/"missing"
    df_no_prev = df[["unique_id", "ds", "y"]].copy()
    no_prev_res = RTEForecastBaseline("auto").compute_residuals(df_no_prev)
    assert (no_prev_res["forecast_source_used"] == "missing").all()
    assert no_prev_res["residual"].isna().all()

    with pytest.raises(ValueError, match="forecast_source"):
        RTEForecastBaseline(forecast_source="invalid")  # type: ignore[arg-type]

    empty_res = RTEForecastBaseline().compute_residuals(df.iloc[0:0])
    assert empty_res.empty
    assert {"y_hat", "residual", "forecast_source_used", "detector_name"}.issubset(empty_res.columns)


def test_baselines_with_dynamic_threshold_and_quality_guard() -> None:
    df = _make_30min_series(days=14)
    # Bruit léger réaliste + pic d'anomalie franche (+12 000 MW) au jour 11
    rng = np.random.default_rng(123)
    df["y"] += rng.normal(0.0, 100.0, size=len(df))
    spike_idx = 48 * 11 + 20
    df.loc[spike_idx : spike_idx + 2, "y"] += 20000.0
    # Un point avec quality_flag != "OK" et un grand écart ne doit pas être classé anomalie réseau
    dq_idx = 48 * 9 + 10
    df.loc[dq_idx, "y"] += 12000.0
    df.loc[dq_idx, "quality_flag"] = "FROZEN_SENSOR"

    res_df = WeeklyLagBaseline(lag_steps=336, calendar_aware=False).compute_residuals(df)
    scored = DynamicThresholdDetector(ewma_span=2, pruning_p=0.13).detect(res_df)

    # Les 336 pas de warm-up NaN ne sont jamais signalés et conservent ewma_error = NaN
    assert not scored["is_anomaly"].iloc[:336].any()
    assert scored["ewma_error"].iloc[:336].isna().all()
    # Le point DQ invalide n'est jamais classé anomalie réseau
    assert not bool(scored.loc[dq_idx, "is_anomaly"])
    # Le pic injecté est détecté
    assert scored.loc[spike_idx : spike_idx + 2, "is_anomaly"].any()

    # Cas tout-NaN (fenêtre < lag_steps) -> aucune exception, eps=0.0
    short_res = WeeklyLagBaseline(lag_steps=336, calendar_aware=False).compute_residuals(df.iloc[:20].copy())
    short_scored = DynamicThresholdDetector(ewma_span=2).detect(short_res)
    assert float(short_scored["threshold_eps"].iloc[0]) == 0.0
    assert not short_scored["is_anomaly"].any()


def test_evaluate_detector_variants_and_benchmark_helpers() -> None:
    df = _make_30min_series(days=14)
    df["prevision_j"] = df["y"] - 400.0
    df["prevision_j1"] = df["y"] - 600.0

    for det in ("baseline_j7", "baseline_j7_strict", "baseline_rte", "baseline_rte_j", "baseline_rte_j1"):
        scored, metrics = evaluate_detector(df, detector_type=det)
        assert metrics["detector"] == det
        assert metrics["num_points"] == len(df)
        assert "num_alert_episodes" in metrics
        assert "alert_episodes_per_week" in metrics
        assert not scored.empty

    assert count_anomaly_episodes(np.array([False, True, True, False, True, False])) == 2
    assert count_anomaly_episodes(np.array([], dtype=bool)) == 0

    scored_rte, _ = evaluate_detector(df, detector_type="baseline_rte")
    summary = summarize_baseline_metrics(scored_rte, freq="30min")
    assert summary["mae_mw"] == pytest.approx(400.0)
    assert summary["bias_mw"] == pytest.approx(400.0)
    assert summary["forecast_source_counts"] == {"prevision_j": len(df)}

    events = [
        {
            "id": "synthetic_event",
            "name": "Synthetic Test Event",
            "category": "test",
            "start_date": "2025-01-10",
            "end_date": "2025-01-12",
            "expected_behavior": "Stable",
        }
    ]
    ev_report = evaluate_reference_events(scored_rte, events)
    assert len(ev_report) == 1
    assert ev_report[0]["rows"] == 48 * 3
    assert ev_report[0]["mae_mw"] == pytest.approx(400.0)


def test_rte_forecast_sanitizes_zero_oob_and_falls_back_to_j1() -> None:
    ds = pd.date_range("2025-03-01", periods=5, freq="30min", tz="UTC")
    df = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": ds,
            "y": [55000.0, 56000.0, 57000.0, 58000.0, 59000.0],
            "prevision_j": [54800.0, 0.0, 125000.0, 0.0, 58800.0],
            "prevision_j1": [54600.0, 55700.0, 56700.0, 0.0, 58600.0],
        }
    )

    auto_clean = RTEForecastBaseline(forecast_source="auto").compute_residuals(df)
    assert auto_clean["forecast_source_used"].tolist() == [
        "prevision_j",
        "prevision_j1",
        "prevision_j1",
        "missing",
        "prevision_j",
    ]
    assert auto_clean["forecast_quality_flag"].tolist() == [
        "OK",
        "FALLBACK_INVALID_J",
        "FALLBACK_INVALID_J",
        "INVALID_BOUNDS",
        "OK",
    ]
    assert auto_clean.loc[1, "residual"] == pytest.approx(300.0)
    assert auto_clean.loc[2, "residual"] == pytest.approx(300.0)
    assert pd.isna(auto_clean.loc[3, "y_hat"])
    assert pd.isna(auto_clean.loc[3, "residual"])

    j_only = RTEForecastBaseline(forecast_source="j").compute_residuals(df)
    assert j_only.loc[1, "forecast_quality_flag"] == "INVALID_BOUNDS"
    assert pd.isna(j_only.loc[1, "residual"])

    raw_mode = RTEForecastBaseline(forecast_source="j", sanitize_forecasts=False).compute_residuals(df)
    assert raw_mode.loc[1, "forecast_quality_flag"] == "OK"
    assert raw_mode.loc[1, "residual"] == pytest.approx(56000.0)


def test_rte_forecast_sanitizes_causal_linear_ramp_without_lookahead() -> None:
    ds_fr = pd.date_range("2025-04-01", periods=10, freq="30min", tz="UTC")
    # Rampe linéaire stricte (-25 MW/pas) sur prevision_j et prevision_j1 pour "FR"
    ramp_j = [46000.0 - 25.0 * i for i in range(10)]
    ramp_j1 = [45500.0 - 20.0 * i for i in range(10)]
    df_fr = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": ds_fr,
            "y": [40000.0] * 10,
            "prevision_j": ramp_j,
            "prevision_j1": ramp_j1,
        }
    )
    # Série "11" normale (non linéaire) : ne doit pas être contaminée par "FR"
    df_11 = pd.DataFrame(
        {
            "unique_id": "11",
            "ds": ds_fr[:4],
            "y": [10000.0] * 4,
            "prevision_j": [16000.0, 16500.0, 15900.0, 17100.0],
            "prevision_j1": [16000.0, 16500.0, 15900.0, 17100.0],
        }
    )
    combined = pd.concat([df_fr, df_11], ignore_index=True)
    baseline = RTEForecastBaseline(forecast_source="auto", linear_ramp_min_steps=6)
    res_orig = baseline.compute_residuals(combined)

    fr_res = res_orig.loc[res_orig["unique_id"] == "FR"].reset_index(drop=True)
    # d1 est défini à partir de l'index 1, d2 à partir de l'index 2 => 6e pas linéaire consécutif = index 7
    assert (fr_res.loc[:6, "forecast_quality_flag"] == "OK").all()
    assert (fr_res.loc[7:, "forecast_quality_flag"] == "INVALID_LINEAR_RAMP").all()
    assert fr_res.loc[7:, "y_hat"].isna().all()
    assert fr_res.loc[7:, "residual"].isna().all()

    # Causalité stricte : modifier le futur (index >= 8) ne change pas les flags <= 7
    mutated = combined.copy()
    mutated.loc[8:9, "prevision_j"] = [52000.0, 54000.0]
    res_mut = baseline.compute_residuals(mutated)
    fr_mut = res_mut.loc[res_mut["unique_id"] == "FR"].reset_index(drop=True)
    pd.testing.assert_series_equal(fr_res.loc[:7, "forecast_quality_flag"], fr_mut.loc[:7, "forecast_quality_flag"])
    assert (res_orig.loc[res_orig["unique_id"] == "11", "forecast_quality_flag"] == "OK").all()


def test_both_baselines_produce_step3_alerts_schema_and_persist(tmp_path: Path) -> None:
    df = _make_30min_series(days=14)
    rng = np.random.default_rng(77)
    df["y"] += rng.normal(0.0, 120.0, size=len(df))
    df["prevision_j"] = df["y"] - rng.normal(0.0, 150.0, size=len(df))
    df["prevision_j1"] = df["y"] - rng.normal(0.0, 250.0, size=len(df))

    # Pic franc (+20 000 MW) sur 3 pas au jour 11 (hors période d'amorçage 7 jours)
    spike_idx = 48 * 11 + 20
    df.loc[spike_idx : spike_idx + 2, "y"] += 20000.0

    required_step3_cols = {
        "alert_id",
        "unique_id",
        "ds",
        "y",
        "y_hat",
        "residual",
        "ewma_error",
        "threshold_eps",
        "anomaly_score",
        "is_anomaly",
        "detector_name",
        "quality_flag",
        "qualification",
    }
    not_null_cols = sorted(required_step3_cols - {"qualification"})

    for detector_type in ("baseline_j7", "baseline_rte"):
        cfg = AppConfig(storage=StorageConfig(backend="parquet", data_dir=tmp_path / detector_type))
        scored = run_detection_pipeline(df, detector_type=detector_type, config=cfg, persist_alerts=True)

        assert required_step3_cols.issubset(scored.columns)
        flagged = scored.loc[scored["is_anomaly"]]
        assert not flagged.empty
        assert not flagged[not_null_cols].isna().any().any()

        persisted = get_store(cfg.storage).read_alerts()
        assert not persisted.empty
        assert required_step3_cols.issubset(persisted.columns)
        assert (persisted["detector_name"] == detector_type).all()
        assert not persisted[not_null_cols].isna().any().any()


def test_reference_event_window_uses_local_days() -> None:
    """Les dates du catalogue sont des jours locaux : 1er mai (UTC+2) et jour de 25 h (passage à l'heure d'hiver)."""
    ds = pd.date_range("2026-04-29", "2026-11-03", freq="30min", tz="UTC")
    local = ds.tz_convert("Europe/Paris")
    in_local_days = (local.date == pd.Timestamp("2026-05-01").date()) | (
        local.date == pd.Timestamp("2026-10-25").date()
    )
    # Résidu de 1 000 MW uniquement pendant les jours locaux des événements : une fenêtre décalée ferait baisser la MAE
    scored = pd.DataFrame(
        {"unique_id": "FR", "ds": ds, "residual": np.where(in_local_days, 1000.0, 0.0), "is_anomaly": False}
    )
    events = [
        {
            "id": "labour_day",
            "name": "1er mai",
            "category": "holiday",
            "start_date": "2026-05-01",
            "end_date": "2026-05-01",
        },
        {
            "id": "dst_autumn",
            "name": "Heure d'hiver",
            "category": "dst_change",
            "start_date": "2026-10-25",
            "end_date": "2026-10-25",
        },
    ]
    report = {r["id"]: r for r in evaluate_reference_events(scored, events)}

    # 01/05 00:00 -> 02/05 00:00 heure de Paris = 30/04 22:00 -> 01/05 22:00 UTC
    assert report["labour_day"]["rows"] == 48
    assert report["labour_day"]["mae_mw"] == pytest.approx(1000.0)
    # Le 25/10/2026 dure 25 h en heure locale : 50 pas de 30 min
    assert report["dst_autumn"]["rows"] == 50
    assert report["dst_autumn"]["mae_mw"] == pytest.approx(1000.0)
