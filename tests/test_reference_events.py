"""Contrôles du catalogue d'événements de référence `configs/reference_events.yaml` (SCRUM-15)."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from anomalies_elec.config import load_reference_events

CATALOG_PATH = Path(__file__).resolve().parents[1] / "configs" / "reference_events.yaml"

REQUIRED_FIELDS = ("id", "name", "category", "start_date", "end_date", "expected_alert")
ALLOWED_CATEGORIES = {
    "cold_wave",
    "heatwave",
    "holiday",
    "social_movement",
    "covid_lockdown",
    "dst_change",
    "energy_crisis",
}
# Catégories exigées par le ticket : vagues de froid, canicules, confinements, grèves, fériés, changements d'heure
REQUIRED_CATEGORIES = {"cold_wave", "heatwave", "covid_lockdown", "social_movement", "holiday", "dst_change"}
# Identifiants utilisés par les notebooks 04/05 et l'EDA : ne jamais les renommer
HISTORICAL_IDS = {"cold_wave_feb_2012", "august_15_weekend", "heatwave_aug_2023", "industrial_strike_mar_2023"}


def _events() -> list[dict]:
    return load_reference_events(CATALOG_PATH)


def test_catalog_size_and_required_fields() -> None:
    events = _events()

    assert 15 <= len(events) <= 30
    for ev in events:
        missing = [field for field in REQUIRED_FIELDS if field not in ev]
        assert not missing, f"{ev.get('id')} : champs manquants {missing}"


def test_ids_are_unique_and_historical_ids_are_kept() -> None:
    ids = [ev["id"] for ev in _events()]

    assert len(ids) == len(set(ids)), "Des identifiants sont en double"
    assert HISTORICAL_IDS <= set(ids)


def test_dates_types_and_categories_are_valid() -> None:
    for ev in _events():
        start = date.fromisoformat(ev["start_date"])
        end = date.fromisoformat(ev["end_date"])
        assert start <= end, f"{ev['id']} : start_date après end_date"
        assert isinstance(ev["expected_alert"], bool), f"{ev['id']} : expected_alert doit valoir true ou false"
        assert ev["category"] in ALLOWED_CATEGORIES, f"{ev['id']} : catégorie inconnue {ev['category']}"


def test_catalog_covers_all_required_categories() -> None:
    categories = {ev["category"] for ev in _events()}

    assert REQUIRED_CATEGORIES <= categories


def test_dst_events_fall_on_real_dst_switch_days() -> None:
    # Un jour de changement d'heure dure 23 h (mars) ou 25 h (octobre) en heure de Paris
    for ev in _events():
        if ev["category"] != "dst_change":
            continue
        assert ev["start_date"] == ev["end_date"], f"{ev['id']} : un changement d'heure dure un seul jour"
        day = date.fromisoformat(ev["start_date"])
        midnight = pd.Timestamp(str(day), tz="Europe/Paris")
        next_midnight = pd.Timestamp(str(day + timedelta(days=1)), tz="Europe/Paris")
        assert next_midnight - midnight != pd.Timedelta(hours=24), f"{ev['id']} : pas un jour de changement d'heure"
