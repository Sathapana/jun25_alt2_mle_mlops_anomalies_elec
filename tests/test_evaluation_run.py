"""Tests du script d'évaluation des détecteurs (SCRUM-27)."""

import numpy as np
import pandas as pd
import pytest

from anomalies_elec.config import load_config
from anomalies_elec.evaluation.run import evaluate_on_series, inject_standard_anomalies, main
from anomalies_elec.features.preprocess import write_processed_partitions


def _four_weeks(freq: str = "30min") -> pd.DataFrame:
    """4 semaines de consommation synthétique (cycle journalier + hebdomadaire + bruit)."""
    ds = pd.date_range("2025-01-06 00:00:00", "2025-02-02 23:30:00", freq=freq, tz="UTC")
    t = np.arange(len(ds))
    steps_per_day = pd.Timedelta(days=1) / pd.Timedelta(freq)
    base = (
        60000.0 + 8000.0 * np.sin(2 * np.pi * t / steps_per_day) + 3000.0 * np.sin(2 * np.pi * t / (7 * steps_per_day))
    )
    noise = np.random.default_rng(0).normal(0.0, 250.0, len(ds))
    return pd.DataFrame({"unique_id": "FR", "ds": ds, "y": base + noise, "prevision_j1": base, "prevision_j": base})


def test_inject_standard_anomalies_places_two_of_each_type_after_warmup() -> None:
    df = _four_weeks()

    out = inject_standard_anomalies(df, warmup_steps=336)

    starts = out["is_true_anomaly"] & ~out["is_true_anomaly"].shift(1, fill_value=False)
    types = out.loc[starts, "anomaly_type"].value_counts().to_dict()
    assert types == {"spike": 2, "dip": 2, "level_shift": 2, "frozen_sensor": 2}
    assert not out.loc[: 336 - 1, "is_true_anomaly"].any()  # la première semaine reste intacte
    assert out.loc[out["anomaly_type"] == "level_shift", "is_true_anomaly"].sum() == 2 * 16  # 2 x 8 h à 30 min


def test_inject_standard_anomalies_rejects_too_short_series() -> None:
    with pytest.raises(ValueError):
        inject_standard_anomalies(_four_weeks().iloc[:400], warmup_steps=336)


def test_evaluate_on_series_returns_metrics_and_budget_check() -> None:
    result = evaluate_on_series(_four_weeks(), detector_type="baseline_rte", config=load_config(), events=[])

    assert result["detector"] == "baseline_rte"
    assert result["n_true_events"] == 8
    assert 0.0 <= result["recall"] <= 1.0
    assert result["alert_budget_per_week"] == 5
    assert isinstance(result["within_alert_budget"], bool)


def test_evaluate_on_series_includes_reference_events_report() -> None:
    # Un événement dans la période (silence attendu) et un hors période (pas de données)
    events = [
        {
            "id": "dans_la_periode",
            "name": "x",
            "category": "test",
            "start_date": "2025-01-20",
            "end_date": "2025-01-21",
            "expected_alert": False,
        },
        {
            "id": "hors_periode",
            "name": "y",
            "category": "test",
            "start_date": "2024-07-14",
            "end_date": "2024-07-14",
            "expected_alert": True,
        },
    ]

    result = evaluate_on_series(_four_weeks(), detector_type="baseline_rte", config=load_config(), events=events)

    outcomes = {ev["id"]: ev["outcome"] for ev in result["reference_events"]["events"]}
    assert outcomes["hors_periode"] == "no_data"
    assert outcomes["dans_la_periode"] in ("correct_silence", "false_alarm")


def test_evaluate_on_series_rejects_unknown_detector() -> None:
    with pytest.raises(ValueError):
        evaluate_on_series(_four_weeks(), detector_type="magic_model", config=load_config())


def test_main_reads_processed_data_and_writes_json(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # On écrit de fausses données traitées dans un dossier temporaire, au même format que le prétraitement
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    cfg = load_config()
    root = tmp_path / cfg.storage.processed_subdir / cfg.preprocessing.level_subdir
    write_processed_partitions(_four_weeks(), root)
    output = tmp_path / "reports" / "eval.json"

    result = main(
        ["--detector", "baseline_rte", "--start", "2025-01-06", "--end", "2025-02-02", "--output", str(output)]
    )

    assert result["n_true_events"] == 8
    assert output.exists()
