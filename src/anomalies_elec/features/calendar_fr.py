"""Enrichissement calendaire français (jours fériés, ponts, fenêtres, vacances scolaires, DST)."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd
from vacances_scolaires_france import SchoolHolidayDates, UnsupportedYearException

logger = logging.getLogger(__name__)

_ZONES = ("A", "B", "C")


def _compute_holiday_window(
    unique_dates: list[date],
    holiday_dates: set[date],
    window_days: int,
) -> dict[date, int | pd.NAType]:
    """Mappe chaque date locale vers l'écart signé (en jours) au jour férié le plus proche."""
    mapping: dict[date, int | pd.NAType] = {}
    for d in unique_dates:
        best_offset: int | None = None
        for offset in range(-window_days, window_days + 1):
            # Si d = h + offset, alors h = d - offset
            if (d - timedelta(days=offset)) in holiday_dates:
                if best_offset is None or abs(offset) < abs(best_offset):
                    best_offset = offset
        mapping[d] = best_offset if best_offset is not None else pd.NA
    return mapping


def _compute_school_holidays_by_zone(unique_dates: list[date]) -> dict[date, dict[str, bool]]:
    """Indique, pour chaque date locale, si chacune des zones A/B/C est en vacances scolaires."""
    calendar = SchoolHolidayDates()
    flags: dict[date, dict[str, bool]] = {}
    warned_years: set[int] = set()
    for d in unique_dates:
        try:
            flags[d] = {zone: calendar.is_holiday_for_zone(d, zone) for zone in _ZONES}
        except UnsupportedYearException:
            if d.year not in warned_years:
                logger.warning("Vacances scolaires non disponibles pour l'année %d ; valeur False appliquée.", d.year)
                warned_years.add(d.year)
            flags[d] = {zone: False for zone in _ZONES}
    return flags


def enrich_french_calendar(
    df: pd.DataFrame,
    timezone: str = "Europe/Paris",
    holiday_window_days: int = 2,
) -> pd.DataFrame:
    """Ajoute les indicateurs calendaires français au DataFrame.

    Colonnes conservées :
    - `is_holiday_fr`, `is_bridge_day`, `is_dst_transition`

    Colonnes ajoutées (Phase 2) :
    - `hour_local`, `local_slot`, `day_of_week_local`, `day_of_week_effective`,
      `holiday_window` (Int8 nullable dans [-window, +window]), `school_holiday_weight`

    Colonnes ajoutées (SCRUM-20) :
    - `is_school_holiday_A`, `is_school_holiday_B`, `is_school_holiday_C`
    """
    if df.empty:
        out = df.copy()
        out["is_holiday_fr"] = pd.Series(dtype=bool)
        out["is_bridge_day"] = pd.Series(dtype=bool)
        out["is_dst_transition"] = pd.Series(dtype=bool)
        out["hour_local"] = pd.Series(dtype="int32")
        out["local_slot"] = pd.Series(dtype="int32")
        out["day_of_week_local"] = pd.Series(dtype="int32")
        out["day_of_week_effective"] = pd.Series(dtype="int32")
        out["holiday_window"] = pd.Series(dtype="Int8")
        out["school_holiday_weight"] = pd.Series(dtype="float64")
        for zone in _ZONES:
            out[f"is_school_holiday_{zone}"] = pd.Series(dtype=bool)
        return out

    out = df.copy()
    ds_utc = pd.to_datetime(out["ds"], utc=True)
    ds_local = ds_utc.dt.tz_convert(timezone)

    min_year = int(ds_local.dt.year.min())
    max_year = int(ds_local.dt.year.max())
    # Inclure année-1 et année+1 pour couvrir les bornes du Nouvel An
    fr_holidays = holidays.country_holidays("FR", years=list(range(min_year - 1, max_year + 2)))
    holiday_dates: set[date] = set(fr_holidays.keys())

    local_dates = ds_local.dt.date
    unique_dates = sorted(set(local_dates))

    out["is_holiday_fr"] = local_dates.isin(holiday_dates)

    # Jour de pont : Lundi si Mardi est férié, ou Vendredi si Jeudi est férié (et non férié lui-même)
    weekdays = ds_local.dt.day_of_week  # 0=Lundi ... 6=Dimanche
    next_day_is_holiday = local_dates.map(lambda d: (d + timedelta(days=1)) in holiday_dates)
    prev_day_is_holiday = local_dates.map(lambda d: (d - timedelta(days=1)) in holiday_dates)

    is_monday_bridge = (weekdays == 0) & next_day_is_holiday & (~out["is_holiday_fr"])
    is_friday_bridge = (weekdays == 4) & prev_day_is_holiday & (~out["is_holiday_fr"])
    out["is_bridge_day"] = is_monday_bridge | is_friday_bridge

    # Changement d'heure été/hiver : jour local qui ne dure pas 24 h (23 h en mars, 25 h en octobre).
    # On calcule la durée entre deux minuits locaux consécutifs, indépendamment des données présentes.
    day_starts = pd.date_range(min(unique_dates), max(unique_dates) + timedelta(days=1), freq="D", tz=timezone)
    is_dst_day = (day_starts[1:] - day_starts[:-1]) != pd.Timedelta(hours=24)
    dst_dates = set(day_starts[:-1][is_dst_day].date)
    out["is_dst_transition"] = local_dates.isin(dst_dates)

    # Indicateurs horaires et de régime effectif (Phase 2)
    out["hour_local"] = ds_local.dt.hour.astype("int32")
    out["local_slot"] = (ds_local.dt.hour * 2 + (ds_local.dt.minute // 30)).astype("int32")
    out["day_of_week_local"] = weekdays.astype("int32")
    out["day_of_week_effective"] = np.where(
        out["is_holiday_fr"],
        6,
        np.where(out["is_bridge_day"], 5, weekdays),
    ).astype("int32")

    window_map = _compute_holiday_window(unique_dates, holiday_dates, holiday_window_days)
    out["holiday_window"] = pd.array(local_dates.map(window_map).tolist(), dtype="Int8")

    school_map = _compute_school_holidays_by_zone(unique_dates)
    zone_columns = []
    for zone in _ZONES:
        zone_map = {d: flags[zone] for d, flags in school_map.items()}
        out[f"is_school_holiday_{zone}"] = local_dates.map(zone_map).astype(bool)
        zone_columns.append(f"is_school_holiday_{zone}")
    # Fraction des zones en vacances (0, 1/3, 2/3 ou 1), calculée à partir des colonnes par zone
    out["school_holiday_weight"] = out[zone_columns].mean(axis=1).astype("float64")

    return out
