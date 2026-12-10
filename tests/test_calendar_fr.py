"""Tests des indicateurs de changement d'heure (SCRUM-20)."""

import pandas as pd

from anomalies_elec.features.calendar_fr import enrich_french_calendar


def _dst_flag_per_local_day(start_utc: str, end_utc: str) -> pd.Series:
    """Construit une grille 15 min en UTC et renvoie `is_dst_transition` par jour local (Paris)."""
    ds = pd.date_range(start_utc, end_utc, freq="15min", tz="UTC", inclusive="left")
    df = pd.DataFrame({"unique_id": "FR", "ds": ds, "y": 50000.0})

    out = enrich_french_calendar(df)

    local_day = out["ds"].dt.tz_convert("Europe/Paris").dt.strftime("%Y-%m-%d")
    return out.groupby(local_day)["is_dst_transition"].any()


def test_dst_flag_march_switch_day_only() -> None:
    # Passage à l'heure d'été : dimanche 29 mars 2026 (journée locale de 23 h)
    # Grille du samedi 28 mars 00:00 au mercredi 1er avril 00:00, heure de Paris
    flags = _dst_flag_per_local_day("2026-03-27 23:00", "2026-03-31 22:00")

    assert not flags["2026-03-28"]
    assert flags["2026-03-29"]
    assert not flags["2026-03-30"]  # le lendemain n'est PAS un jour de changement d'heure
    assert not flags["2026-03-31"]


def test_dst_flag_october_switch_day_only() -> None:
    # Passage à l'heure d'hiver : dimanche 25 octobre 2026 (journée locale de 25 h)
    # Grille du samedi 24 octobre 00:00 au mercredi 28 octobre 00:00, heure de Paris
    flags = _dst_flag_per_local_day("2026-10-23 22:00", "2026-10-27 23:00")

    assert not flags["2026-10-24"]
    assert flags["2026-10-25"]
    assert not flags["2026-10-26"]  # le lendemain n'est PAS un jour de changement d'heure
    assert not flags["2026-10-27"]
