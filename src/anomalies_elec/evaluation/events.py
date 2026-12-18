"""Croisement `expected_alert` × alertes du détecteur sur les événements de référence (SCRUM-27).

S'appuie sur `evaluate_reference_events()` (SCRUM-17), qui compte les alertes dans la fenêtre de
chaque événement de `configs/reference_events.yaml`, et compare ce résultat à `expected_alert`.
"""

from typing import Any

import pandas as pd

from anomalies_elec.models.baselines import evaluate_reference_events

# Les 4 cas possibles quand on compare l'attendu et ce que le détecteur a fait,
# plus 2 cas où l'on ne peut pas conclure.
OUTCOMES = ("detected", "missed", "false_alarm", "correct_silence", "no_data", "unknown")


def _classify(expected_alert: Any, alerted: bool, has_data: bool) -> str:
    """Range un événement dans l'une des cases de `OUTCOMES`."""
    if not has_data:
        return "no_data"  # l'événement n'est pas dans la période évaluée
    if not isinstance(expected_alert, bool):
        return "unknown"  # pas de `expected_alert` dans le catalogue
    if expected_alert:
        return "detected" if alerted else "missed"
    return "false_alarm" if alerted else "correct_silence"


def evaluate_event_expectations(scored_df: pd.DataFrame, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Pour chaque événement : le détecteur a-t-il alerté, et était-ce attendu ?

    Renvoie un résumé (nombre d'événements par cas, taux) et le détail par événement.
    """
    expected_by_id = {ev["id"]: ev.get("expected_alert") for ev in events}

    details = []
    for result in evaluate_reference_events(scored_df, events):
        expected_alert = expected_by_id.get(result["id"])
        alerted = result["alert_episodes"] > 0
        outcome = _classify(expected_alert, alerted, has_data=result["valid_rows"] > 0)
        details.append({**result, "expected_alert": expected_alert, "alerted": alerted, "outcome": outcome})

    counts = {outcome: sum(1 for d in details if d["outcome"] == outcome) for outcome in OUTCOMES}
    with_alert_expected = counts["detected"] + counts["missed"]
    without_alert_expected = counts["false_alarm"] + counts["correct_silence"]

    summary = {
        **counts,
        # Parmi les événements qui devaient alerter, combien l'ont fait ?
        "event_recall": counts["detected"] / with_alert_expected if with_alert_expected else None,
        # Parmi les événements qui ne devaient PAS alerter, combien ont alerté quand même ?
        "event_false_alarm_rate": counts["false_alarm"] / without_alert_expected if without_alert_expected else None,
    }
    return {"summary": summary, "events": details}
