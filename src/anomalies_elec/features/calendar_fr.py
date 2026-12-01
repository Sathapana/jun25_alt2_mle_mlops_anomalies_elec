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


def _compute_school_holiday_weights(unique_dates: list[date]) -> dict[date, float]:
    """Calcule la fraction des zones A/B/C en vacances scolaires pour chaque date locale."""
    calendar = SchoolHolidayDates()
    weights: dict[date, float] = {}
    warned_years: set[int] = set()
    for d in unique_dates:
        try:
            in_holiday = sum(1 for zone in _ZONES if calendar.is_holiday_for_zone(d, zone))
            weights[d] = in_holiday / len(_ZONES)
        except UnsupportedYearException:
            if d.year not in warned_years:
                logger.warning("Vacances scolaires non disponibles pour l'année %d ; valeur 0.0 appliquée.", d.year)
                warned_years.add(d.year)
            weights[d] = 0.0
    return weights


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

    # Changement d'heure été/hiver : jour local où le décalage UTC change par rapport à la veille
    utc_offsets = ds_local.map(lambda ts: ts.utcoffset())
    day_offsets = pd.DataFrame({"local_date": local_dates, "offset": utc_offsets}).drop_duplicates(
        subset=["local_date"]
    )
    day_offsets["offset_changed"] = day_offsets["offset"] != day_offsets["offset"].shift(1)
    if not day_offsets.empty:
        day_offsets.iloc[0, day_offsets.columns.get_loc("offset_changed")] = False

    offsets_per_day = (
        pd.DataFrame({"local_date": local_dates, "offset": utc_offsets}).groupby("local_date")["offset"].nunique()
    )
    dst_dates = set(offsets_per_day[offsets_per_day > 1].index).union(
        set(day_offsets.loc[day_offsets["offset_changed"], "local_date"])
    )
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

    school_map = _compute_school_holiday_weights(unique_dates)
    out["school_holiday_weight"] = local_dates.map(school_map).astype("float64")

    return out
