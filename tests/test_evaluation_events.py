"""Tests du croisement expected_alert × alertes sur les événements de référence (SCRUM-27)."""

import pandas as pd
import pytest

from anomalies_elec.evaluation.events import evaluate_event_expectations


def _scored_days() -> pd.DataFrame:
    """Du 1er au 6 février 2025, au pas de 30 min, avec des alertes placées à la main."""
    ds = pd.date_range("2025-02-01 00:00:00", "2025-02-06 23:30:00", freq="30min", tz="UTC")
    df = pd.DataFrame({"unique_id": "FR", "ds": ds, "residual": 100.0, "is_anomaly": False})
    noon = df["ds"].dt.hour == 12
    df.loc[noon & (df["ds"].dt.day == 1), "is_anomaly"] = True  # alerte le 1er février
    df.loc[noon & (df["ds"].dt.day == 3), "is_anomaly"] = True  # alerte le 3 février
    return df


def _event(event_id: str, day: str, expected_alert: object) -> dict:
    return {
        "id": event_id,
        "name": event_id,
        "category": "test",
        "start_date": day,
        "end_date": day,
        "expected_alert": expected_alert,
    }


def test_each_event_gets_the_right_outcome() -> None:
    events = [
        _event("alerte_attendue_et_vue", "2025-02-01", True),
        _event("alerte_attendue_manquee", "2025-02-02", True),
        _event("fausse_alerte", "2025-02-03", False),
        _event("silence_correct", "2025-02-04", False),
        _event("hors_periode", "2024-07-14", True),
        _event("sans_expected_alert", "2025-02-05", None),
    ]

    report = evaluate_event_expectations(_scored_days(), events)

    outcomes = {ev["id"]: ev["outcome"] for ev in report["events"]}
    assert outcomes == {
        "alerte_attendue_et_vue": "detected",
        "alerte_attendue_manquee": "missed",
        "fausse_alerte": "false_alarm",
        "silence_correct": "correct_silence",
        "hors_periode": "no_data",
        "sans_expected_alert": "unknown",
    }


def test_summary_counts_and_rates() -> None:
    events = [
        _event("alerte_attendue_et_vue", "2025-02-01", True),
        _event("alerte_attendue_manquee", "2025-02-02", True),
        _event("fausse_alerte", "2025-02-03", False),
        _event("silence_correct", "2025-02-04", False),
    ]

    summary = evaluate_event_expectations(_scored_days(), events)["summary"]

    assert summary["detected"] == 1
    assert summary["missed"] == 1
    assert summary["false_alarm"] == 1
    assert summary["correct_silence"] == 1
    assert summary["event_recall"] == pytest.approx(0.5)  # 1 événement attendu vu sur 2
    assert summary["event_false_alarm_rate"] == pytest.approx(0.5)  # 1 fausse alerte sur 2


def test_rates_are_none_when_nothing_to_compare() -> None:
    summary = evaluate_event_expectations(_scored_days(), [_event("hors_periode", "2024-07-14", True)])["summary"]

    assert summary["no_data"] == 1
    assert summary["event_recall"] is None
    assert summary["event_false_alarm_rate"] is None
