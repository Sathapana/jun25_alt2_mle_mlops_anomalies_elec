"""Tests de l'injection d'anomalies synthétiques (SCRUM-27)."""

import pandas as pd
import pytest

from anomalies_elec.evaluation.synthetic import (
    inject_frozen_sensor,
    inject_level_shift,
    inject_spike,
)


def _flat_series(n_points: int = 96) -> pd.DataFrame:
    """Une journée de consommation constante à 60 000 MW : facile à vérifier à la main."""
    ds = pd.date_range("2025-01-13 00:00:00", periods=n_points, freq="15min", tz="UTC")
    return pd.DataFrame({"unique_id": "FR", "ds": ds, "y": 60000.0})


def _ramp_series(n_points: int = 96) -> pd.DataFrame:
    """Une consommation qui monte de 100 MW à chaque pas : chaque valeur est différente."""
    df = _flat_series(n_points)
    df["y"] = 60000.0 + 100.0 * df.index
    return df


def test_inject_spike_adds_magnitude_and_labels_rows() -> None:
    df = _flat_series()

    out = inject_spike(df, start=10, n_steps=3, magnitude=8000.0)

    assert out.loc[10:12, "y"].tolist() == [68000.0, 68000.0, 68000.0]
    assert out.loc[9, "y"] == 60000.0  # juste avant : inchangé
    assert out.loc[13, "y"] == 60000.0  # juste après : inchangé
    assert out["is_true_anomaly"].sum() == 3
    assert out.loc[10:12, "anomaly_type"].tolist() == ["spike", "spike", "spike"]
    assert (df["y"] == 60000.0).all()  # la série d'origine n'est pas modifiée


def test_inject_negative_magnitude_creates_dip() -> None:
    out = inject_spike(_flat_series(), start=40, n_steps=2, magnitude=-8000.0)

    assert out.loc[40:41, "y"].tolist() == [52000.0, 52000.0]
    assert out.loc[40:41, "anomaly_type"].tolist() == ["dip", "dip"]


def test_inject_spike_rejects_window_outside_series() -> None:
    with pytest.raises(ValueError):
        inject_spike(_flat_series(), start=95, n_steps=3, magnitude=8000.0)


def test_inject_level_shift_moves_a_long_window() -> None:
    # Baisse de 5 000 MW pendant 8 heures (32 quarts d'heure), de la position 20 à 51
    out = inject_level_shift(_flat_series(), start=20, n_steps=32, magnitude=-5000.0)

    assert (out.loc[20:51, "y"] == 55000.0).all()
    assert out.loc[19, "y"] == 60000.0
    assert out.loc[52, "y"] == 60000.0
    assert out["is_true_anomaly"].sum() == 32
    assert (out.loc[20:51, "anomaly_type"] == "level_shift").all()


def test_inject_frozen_sensor_repeats_first_value() -> None:
    # Sur une rampe, chaque valeur est différente : un capteur bloqué se voit tout de suite
    out = inject_frozen_sensor(_ramp_series(), start=30, n_steps=8)

    assert (out.loc[30:37, "y"] == 63000.0).all()  # 60 000 + 100 x 30, répété 8 fois
    assert out.loc[38, "y"] == 63800.0  # juste après : la rampe reprend normalement
    assert (out.loc[30:37, "anomaly_type"] == "frozen_sensor").all()


def test_injections_can_be_combined_without_losing_labels() -> None:
    out = inject_spike(_ramp_series(), start=10, n_steps=2, magnitude=8000.0)
    out = inject_frozen_sensor(out, start=50, n_steps=4)

    assert out["is_true_anomaly"].sum() == 6  # 2 pas de pic + 4 pas de capteur bloqué
    assert out.loc[10, "anomaly_type"] == "spike"
    assert out.loc[50, "anomaly_type"] == "frozen_sensor"


def test_inject_frozen_sensor_rejects_window_outside_series() -> None:
    with pytest.raises(ValueError):
        inject_frozen_sensor(_flat_series(), start=-1, n_steps=4)
