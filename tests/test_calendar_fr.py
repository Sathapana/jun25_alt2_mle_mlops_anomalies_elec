"""Tests des indicateurs calendaires : changement d'heure et vacances scolaires par zone (SCRUM-20)."""

import pandas as pd
import pytest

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


def test_school_holidays_by_zone() -> None:
    # Dates choisies pour que les zones A, B et C ne soient pas toutes dans le même état
    ds = pd.to_datetime(
        [
            "2026-02-10 11:00:00+00:00",  # vacances d'hiver : zone A seulement
            "2026-03-04 11:00:00+00:00",  # vacances d'hiver : zone C seulement
            "2026-03-10 11:00:00+00:00",  # jour d'école partout
            "2026-12-22 11:00:00+00:00",  # vacances de Noël : toutes les zones
        ],
        utc=True,
    )
    df = pd.DataFrame({"unique_id": "FR", "ds": ds, "y": 50000.0})

    out = enrich_french_calendar(df)

    assert out["is_school_holiday_A"].tolist() == [True, False, False, True]
    assert out["is_school_holiday_B"].tolist() == [False, False, False, True]
    assert out["is_school_holiday_C"].tolist() == [False, True, False, True]
    # La colonne existante reste cohérente : fraction des zones en vacances
    assert out["school_holiday_weight"].tolist() == pytest.approx([1 / 3, 1 / 3, 0.0, 1.0])


def _dst_flag_single_row(ts_utc: str) -> bool:
    """Appelle l'enrichissement sur une seule ligne et renvoie `is_dst_transition`."""
    df = pd.DataFrame({"unique_id": ["FR"], "ds": pd.to_datetime([ts_utc], utc=True), "y": [50000.0]})
    return bool(enrich_french_calendar(df)["is_dst_transition"].iloc[0])


def test_dst_flag_single_row() -> None:
    # Appel ponctuel (ex. API /detect) : une seule ligne, sans le reste de la journée
    assert _dst_flag_single_row("2026-03-29 12:00:00+00:00")  # jour J de mars
    assert _dst_flag_single_row("2026-10-25 12:00:00+00:00")  # jour J d'octobre
    assert not _dst_flag_single_row("2026-03-30 12:00:00+00:00")  # lendemain de mars
    assert not _dst_flag_single_row("2026-10-26 12:00:00+00:00")  # lendemain d'octobre
