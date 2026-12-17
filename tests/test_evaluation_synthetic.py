"""Tests de l'injection d'anomalies synthétiques (SCRUM-27)."""

import pandas as pd
import pytest

from anomalies_elec.evaluation.synthetic import inject_spike


def _flat_series(n_points: int = 96) -> pd.DataFrame:
    """Une journée de consommation constante à 60 000 MW : facile à vérifier à la main."""
    ds = pd.date_range("2025-01-13 00:00:00", periods=n_points, freq="15min", tz="UTC")
    return pd.DataFrame({"unique_id": "FR", "ds": ds, "y": 60000.0})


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
