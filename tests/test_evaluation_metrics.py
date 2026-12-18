"""Tests des métriques d'évaluation des détecteurs (SCRUM-27)."""

import math

import pandas as pd
import pytest

from anomalies_elec.evaluation.metrics import compute_detection_metrics


def _day_with(true_positions: list[int], alert_positions: list[int]) -> pd.DataFrame:
    """Une journée (96 quarts d'heure) avec la vérité et les alertes placées à la main."""
    ds = pd.date_range("2025-01-13 00:00:00", periods=96, freq="15min", tz="UTC")
    df = pd.DataFrame({"ds": ds, "is_true_anomaly": False, "is_anomaly": False})
    df.loc[true_positions, "is_true_anomaly"] = True
    df.loc[alert_positions, "is_anomaly"] = True
    return df


def test_perfect_detector() -> None:
    # Une anomalie aux positions 10-12, et le détecteur alerte exactement au même endroit
    metrics = compute_detection_metrics(_day_with(true_positions=[10, 11, 12], alert_positions=[10, 11, 12]))

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["mean_detection_delay_min"] == 0.0
    assert metrics["alerts_per_week"] == pytest.approx(7.0)  # 1 alerte en 1 jour = 7 par semaine


def test_late_detection_missed_anomaly_and_false_alert() -> None:
    # Deux vraies anomalies : 10-12 (détectée avec 15 min de retard) et 40-43 (ratée).
    # Une fausse alerte en 70, là où il n'y a rien.
    metrics = compute_detection_metrics(
        _day_with(true_positions=[10, 11, 12, 40, 41, 42, 43], alert_positions=[11, 12, 70])
    )

    assert metrics["n_true_events"] == 2
    assert metrics["n_detected_events"] == 1
    assert metrics["n_alert_events"] == 2  # le bloc 11-12 et le point 70
    assert metrics["recall"] == 0.5  # 1 anomalie trouvée sur 2
    assert metrics["precision"] == 0.5  # 1 bonne alerte sur 2
    assert metrics["mean_detection_delay_min"] == 15.0  # anomalie à 10, première alerte à 11
    assert metrics["alerts_per_week"] == pytest.approx(14.0)  # 2 alertes en 1 jour


def test_detector_that_never_alerts() -> None:
    metrics = compute_detection_metrics(_day_with(true_positions=[10, 11], alert_positions=[]))

    assert metrics["recall"] == 0.0
    assert metrics["alerts_per_week"] == 0.0
    assert math.isnan(metrics["precision"])  # aucune alerte : la précision n'a pas de sens
    assert math.isnan(metrics["mean_detection_delay_min"])
