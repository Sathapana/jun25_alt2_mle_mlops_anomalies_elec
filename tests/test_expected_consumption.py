"""Tests du modèle de consommation attendue (SCRUM-22) sur données synthétiques."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalies_elec.config import AppConfig, StorageConfig
from anomalies_elec.features.preprocess import write_processed_partitions
from anomalies_elec.models import expected_consumption as ec
from anomalies_elec.models.expected_consumption import (
    ExpectedConsumptionModel,
    InSampleWarning,
    ShortTrainingWarning,
)

NOISE_MW = 200.0
TRAIN_DAYS = 730


def make_series(days: int = 800, start: str = "2022-01-01", seed: int = 0) -> pd.DataFrame:
    """Série 30 min dont la vraie structure est connue : profil journalier x type de jour + effet du froid."""
    rng = np.random.default_rng(seed)
    ds = pd.date_range(start, periods=days * 48, freq="30min", tz="UTC")
    local = ds.tz_convert("Europe/Paris")
    slot = (local.hour * 2 + local.minute // 30).to_numpy()
    weekday = local.dayofweek.to_numpy()

    daily_shape = 8000.0 * np.sin(2.0 * np.pi * (slot - 12) / 48.0)
    weekend_drop = np.where(weekday >= 5, -6000.0, 0.0)
    hdd = np.clip(8.0 + 6.0 * np.sin(2.0 * np.pi * np.arange(len(ds)) / (48 * 9.0)), 0.0, None)
    # Le froid pèse plus le soir (pas 36 = 18 h) que la nuit
    heat_per_degree = 600.0 + 400.0 * np.exp(-(((slot - 36) / 6.0) ** 2))
    y = 55000.0 + daily_shape + weekend_drop + heat_per_degree * hdd + rng.normal(0.0, NOISE_MW, len(ds))

    return pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": ds,
            "y": y,
            "quality_flag": "OK",
            "day_of_week_effective": weekday.astype("int32"),
            "is_holiday_fr": False,
            "is_bridge_day": False,
            "school_holiday_weight": 0.0,
            "hdd": hdd,
            "cdd": 0.0,
            "prevision_j": y + rng.normal(0.0, 500.0, len(ds)),
        }
    )


@pytest.fixture()
def series() -> pd.DataFrame:
    return make_series()


@pytest.fixture()
def split(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 2 ans d'entraînement (au moins un an : la composante annuelle doit être identifiable)
    cut = series["ds"].iloc[TRAIN_DAYS * 48]
    return series.loc[series["ds"] < cut], series.loc[series["ds"] >= cut]


def fitted_model(train: pd.DataFrame, **kwargs: object) -> ExpectedConsumptionModel:
    return ExpectedConsumptionModel(fourier_order=1, **kwargs).fit(train)


def test_out_of_sample_error_close_to_noise(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    scored = fitted_model(train, level_correction_days=0).compute_residuals(test)
    assert len(scored) == len(test)
    assert scored["residual"].abs().mean() < 2.0 * NOISE_MW
    assert {"y_hat", "y_hat_structural", "level_correction", "residual", "detector_name"} <= set(scored.columns)
    assert (scored["detector_name"] == "expected_model").all()


def test_cold_effect_depends_on_time_of_day(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    model = fitted_model(train, level_correction_days=0)
    colder = test.assign(hdd=test["hdd"] + 5.0)
    delta = pd.Series(model.predict_structural(colder) - model.predict_structural(test))
    slot = pd.to_datetime(test["ds"]).dt.tz_convert("Europe/Paris").dt.hour.to_numpy()
    evening = delta[slot == 18].mean()
    night = delta[slot == 3].mean()
    # Effet vrai : ~1000 MW/°C à 18 h contre ~600 MW/°C la nuit, pour +5 °C
    assert evening == pytest.approx(5 * 1000.0, rel=0.15)
    assert night == pytest.approx(5 * 600.0, rel=0.15)


def test_level_correction_is_causal(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    model = fitted_model(train)
    base = model.compute_residuals(test)

    last_day = pd.to_datetime(test["ds"]).dt.tz_convert("Europe/Paris").dt.date.max()
    shocked = test.copy()
    is_last_day = pd.to_datetime(shocked["ds"]).dt.tz_convert("Europe/Paris").dt.date == last_day
    shocked.loc[is_last_day, "y"] += 20000.0
    after = model.compute_residuals(shocked)

    # Un choc le dernier jour ne doit modifier la correction d'aucun jour, y compris ce jour-là
    np.testing.assert_allclose(after["level_correction"], base["level_correction"])


def test_level_correction_absorbs_persistent_shift(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    shifted = test.assign(y=test["y"] + 3000.0)
    scored = fitted_model(train, level_correction_days=7).compute_residuals(shifted)
    day = pd.to_datetime(scored["ds"]).dt.tz_convert("Europe/Paris").dt.floor("D")
    daily_residual = scored.groupby(day)["residual"].mean()
    assert daily_residual.iloc[0] == pytest.approx(3000.0, abs=300.0)
    # Derniers jours complets (le dernier jour local n'a que quelques points)
    assert abs(daily_residual.iloc[-8:-1].mean()) < 150.0


def test_one_anomalous_day_does_not_shift_next_days(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    model = fitted_model(train, level_correction_days=7)
    day = pd.to_datetime(test["ds"]).dt.tz_convert("Europe/Paris").dt.floor("D")
    target = day.unique()[10]
    shocked = test.copy()
    shocked.loc[(day == target).to_numpy(), "y"] -= 5000.0
    scored = model.compute_residuals(shocked)
    next_day = pd.to_datetime(scored["ds"]).dt.tz_convert("Europe/Paris").dt.floor("D") == day.unique()[11]
    # Médiane sur 7 jours : une seule journée anormale ne crée pas d'« anomalie fantôme » le lendemain
    assert abs(scored.loc[next_day, "level_correction"].mean()) < 300.0


def test_history_only_warms_up_level_correction(series: pd.DataFrame) -> None:
    train = series.iloc[: 700 * 48]
    history = series.iloc[700 * 48 : TRAIN_DAYS * 48].assign(y=lambda d: d["y"] + 2500.0)
    test = series.iloc[TRAIN_DAYS * 48 :].assign(y=lambda d: d["y"] + 2500.0)
    model = fitted_model(train, level_correction_days=7)

    without = model.compute_residuals(test)
    with_history = model.compute_residuals(test, history=history)
    assert len(with_history) == len(test)
    first_day = with_history["ds"] < with_history["ds"].min() + pd.Timedelta(hours=12)
    assert without.loc[first_day, "level_correction"].abs().max() == 0.0
    assert with_history.loc[first_day, "level_correction"].mean() == pytest.approx(2500.0, abs=300.0)


def test_in_sample_prediction_warns(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    model = fitted_model(train)
    with pytest.warns(InSampleWarning):
        model.compute_residuals(train.iloc[-96:])


def test_short_training_window_warns(series: pd.DataFrame) -> None:
    with pytest.warns(ShortTrainingWarning):
        fitted_model(series.iloc[: 120 * 48])


def test_missing_weather_gives_nan_expected_value(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    model = fitted_model(train, level_correction_days=0)
    holes = test.copy()
    holes.loc[holes.index[:5], "hdd"] = np.nan
    scored = model.compute_residuals(holes)
    assert scored["y_hat"].iloc[:5].isna().all()
    assert scored["y_hat"].iloc[5:].notna().all()


def test_fit_ignores_flagged_points(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, test = split
    polluted = train.copy()
    polluted.loc[polluted.index[::10], "y"] = 0.0
    polluted.loc[polluted.index[::10], "quality_flag"] = "MISSING_VALUE"
    scored = fitted_model(polluted, level_correction_days=0).compute_residuals(test)
    assert scored["residual"].abs().mean() < 2.0 * NOISE_MW


def test_save_and_load_give_identical_predictions(split: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    train, test = split
    model = fitted_model(train)
    path = model.save(tmp_path / "model.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model"] == "expected_consumption"
    assert payload["train"]["n_train_points"] == len(train)

    reloaded = ExpectedConsumptionModel.load(path)
    np.testing.assert_allclose(reloaded.compute_residuals(test)["y_hat"], model.compute_residuals(test)["y_hat"])


def test_incompatible_artifact_is_rejected(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    payload = fitted_model(split[0]).to_dict()
    payload["coef"] = payload["coef"][:-1]
    with pytest.raises(ValueError, match="coefficients"):
        ExpectedConsumptionModel.from_dict(payload)


def test_errors_are_explicit(series: pd.DataFrame, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="pas entraîné"):
        ExpectedConsumptionModel().compute_residuals(series)
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        ExpectedConsumptionModel().fit(series.drop(columns=["hdd"]))
    with pytest.raises(FileNotFoundError):
        ExpectedConsumptionModel.load(tmp_path / "absent.json")


def test_training_window_uses_only_past_years() -> None:
    df = make_series(days=5 * 365, start="2019-01-01")
    train_end = pd.Timestamp("2023-01-01", tz="UTC")
    window = ec.select_training_window(df, train_end, train_years=3)
    assert window["ds"].min() >= pd.Timestamp("2020-01-01", tz="UTC")
    assert window["ds"].max() < train_end


def test_cli_trains_and_backtests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    cfg = AppConfig(storage=StorageConfig(data_dir=tmp_path))
    df = make_series(days=200, start="2024-01-01")  # entraînement court : avertissement attendu
    write_processed_partitions(df, tmp_path / "processed" / cfg.preprocessing.level_subdir)
    monkeypatch.setattr(ec, "load_config", lambda: cfg)

    with pytest.warns(ShortTrainingWarning):
        assert ec.main(["--train-end", "2024-06-01"]) == 0
    artifact = ec.artifact_path(cfg)
    assert artifact.exists()
    assert ExpectedConsumptionModel.load(artifact).train_info_["train_end"] < "2024-06-01"
    capsys.readouterr()

    with pytest.warns(ShortTrainingWarning):
        assert ec.main(["--backtest", "2024-06-01", "2024-06-30"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["expected_model"]["n"] == 30 * 48
    assert "rte_forecast_j" in report


def test_evaluate_detector_uses_trained_artifact(split: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path) -> None:
    from anomalies_elec.pipelines.train_flow import evaluate_detector

    train, test = split
    cfg = AppConfig(storage=StorageConfig(data_dir=tmp_path))
    with pytest.raises(FileNotFoundError):
        evaluate_detector(test, detector_type="expected_model", config=cfg)

    fitted_model(train).save(ec.artifact_path(cfg))
    scored, metrics = evaluate_detector(test, detector_type="expected_model", config=cfg)
    assert metrics["detector"] == "expected_model"
    assert metrics["residual_mae_mw"] < 2.0 * NOISE_MW
    assert {"is_anomaly", "anomaly_score", "threshold_eps"} <= set(scored.columns)
