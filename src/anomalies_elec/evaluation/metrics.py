"""Métriques d'évaluation d'un détecteur sur des anomalies connues (SCRUM-27).

On compare deux colonnes booléennes d'une même série :
- `is_true_anomaly` : la vérité (anomalies injectées, voir `synthetic.py`) ;
- `is_anomaly` : les alertes du détecteur.

Les métriques sont calculées par **événement** : un bloc de pas consécutifs à True compte pour 1,
qu'il dure 15 minutes ou 8 heures.
"""

import math

import pandas as pd


def _find_runs(flags: pd.Series) -> list[tuple[int, int]]:
    """Renvoie la position de début et de fin (incluse) de chaque bloc consécutif de True."""
    runs: list[tuple[int, int]] = []
    start = None
    for pos, value in enumerate(flags.tolist()):
        if value and start is None:
            start = pos  # un bloc commence
        elif not value and start is not None:
            runs.append((start, pos - 1))  # le bloc s'est terminé au pas précédent
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))  # un bloc encore ouvert à la fin de la série
    return runs


def compute_detection_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Calcule précision, rappel, délai moyen de détection et alertes par semaine."""
    truth = df["is_true_anomaly"].fillna(False).astype(bool).reset_index(drop=True)
    alerts = df["is_anomaly"].fillna(False).astype(bool).reset_index(drop=True)
    ds = pd.to_datetime(df["ds"]).reset_index(drop=True)

    true_events = _find_runs(truth)
    alert_events = _find_runs(alerts)

    # Rappel et délai : pour chaque vraie anomalie, le détecteur a-t-il alerté pendant sa durée ?
    detected_events = 0
    delays_min: list[float] = []
    for start, end in true_events:
        alert_positions = [pos for pos in range(start, end + 1) if alerts[pos]]
        if alert_positions:
            detected_events += 1
            first_alert = alert_positions[0]
            delays_min.append((ds[first_alert] - ds[start]).total_seconds() / 60)

    # Précision : parmi les alertes, combien tombent sur une vraie anomalie ?
    correct_alerts = sum(1 for start, end in alert_events if truth[start : end + 1].any())

    # Alertes par semaine : nombre d'alertes rapporté à la durée couverte par la série
    step = ds.diff().median() if len(ds) > 1 else pd.Timedelta(0)
    n_weeks = (ds.max() - ds.min() + step) / pd.Timedelta(weeks=1) if len(ds) else 0.0

    return {
        "n_true_events": len(true_events),
        "n_detected_events": detected_events,
        "n_alert_events": len(alert_events),
        "n_correct_alerts": correct_alerts,
        "precision": correct_alerts / len(alert_events) if alert_events else math.nan,
        "recall": detected_events / len(true_events) if true_events else math.nan,
        "mean_detection_delay_min": sum(delays_min) / len(delays_min) if delays_min else math.nan,
        "alerts_per_week": len(alert_events) / n_weeks if n_weeks else math.nan,
    }
