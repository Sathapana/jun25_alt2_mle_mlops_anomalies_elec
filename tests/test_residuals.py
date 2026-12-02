"""Tests unitaires Étape 6 : extraction des résidus MSTL robustes, intervalles 99% et flux EWMA."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomalies_elec.config import AppConfig, ModelsConfig, PreprocessingConfig, StorageConfig
from anomalies_elec.features.preprocess import (
    preprocess_series,
    read_processed_partitions,
    write_processed_partitions,
)
from anomalies_elec.features.residuals import (
    build_residual_features,
    compute_parallel_error_streams,
    extract_mstl_components,
    inverse_boxcox,
)

HAS_STATSFORECAST = importlib.util.find_spec("statsforecast") is not None
requires_statsforecast = pytest.mark.skipif(
    not HAS_STATSFORECAST,
    reason="statsforecast est une dépendance optionnelle (`uv sync --extra mlops`)",
)


def _synthetic_processed_28d(tmp_path: Path) -> pd.DataFrame:
    n_points = 48 * 28
    ds = pd.date_range("2025-01-01 00:00:00", periods=n_points, freq="30min", tz="UTC")
    rng = np.random.default_rng(7)
    t = np.arange(n_points)
    base = 60000.0 + 7000.0 * np.sin(2.0 * np.pi * t / 48.0)
    y = base + rng.normal(0.0, 200.0, size=n_points)
    # Pic franc (+10 000 MW) à l'indice 1000 (sur 4 cycles hebdomadaires pour MSTL robuste)
    y[1000] += 10000.0
    raw = pd.DataFrame({"ds": ds, "consommation": y, "prevision_j1": base, "prevision_j": base})
    weather = pd.DataFrame({"unique_id": "FR", "ds": ds, "temperature_2m": 8.0})
    cfg = AppConfig(storage=StorageConfig(data_dir=tmp_path))
    return preprocess_series(raw, weather_df=weather, config=cfg)


@requires_statsforecast
def test_extract_mstl_components_robust_and_99_intervals(tmp_path: Path) -> None:
    proc = _synthetic_processed_28d(tmp_path)
    # 28 cycles journaliers (48) pour que la pondération bisquare robuste (STL) isole le pic
    res = extract_mstl_components(
        proc,
        season_lengths=[48],
        freq="30min",
        level=99,
        robust=True,
        use_boxcox=False,
    )
    for col in ("y_hat_mstl", "mstl_lo_99", "mstl_hi_99", "mstl_outside_99", "residual_mstl"):
        assert col in res.columns

    # Le pic injecté (+10 000 MW) doit sortir de l'intervalle 99%
    assert bool(res.loc[1000, "mstl_outside_99"])
    assert float(res["mstl_outside_99"].mean()) < 0.05


@requires_statsforecast
def test_extract_mstl_components_boxcox_inverse_transform(tmp_path: Path) -> None:
    proc = _synthetic_processed_28d(tmp_path)
    res = extract_mstl_components(
        proc,
        season_lengths=[48, 336],
        freq="30min",
        level=99,
        robust=True,
        use_boxcox=True,
        boxcox_lambda=0.19,
    )
    assert (res["mstl_lo_99"] < res["y_hat_mstl"]).all()
    assert (res["y_hat_mstl"] < res["mstl_hi_99"]).all()
    # Vérifie que l'échelle est bien revenue en MW (~50k-70k)
    assert 45000.0 < float(res["y_hat_mstl"].median()) < 75000.0

    # Test unitaire exact de inverse_boxcox
    z = (np.power(50000.0, 0.19) - 1.0) / 0.19
    assert float(inverse_boxcox(np.array([z]), 0.19)[0]) == pytest.approx(50000.0)


def test_compute_parallel_error_streams_and_ewma() -> None:
    ds = pd.date_range("2025-01-01 00:00:00", periods=4, freq="30min", tz="UTC")
    df = pd.DataFrame(
        {
            "unique_id": "FR",
            "ds": ds,
            "y": [50000.0, 50200.0, 51000.0, 50000.0],
            "y_lag_effective_7d": [50000.0, 50000.0, 50000.0, 50000.0],
            "prevision_j": [50000.0, 50100.0, 50000.0, 50000.0],
            "prevision_j1": [50000.0, 50100.0, 50000.0, 50000.0],
            "residual_mstl": [0.0, 100.0, 1100.0, 100.0],
        }
    )
    out = compute_parallel_error_streams(df, ewma_span=2)
    assert out["err_j7_effective"].tolist() == pytest.approx([0.0, 200.0, 1000.0, 0.0])
    assert out["err_rte"].tolist() == pytest.approx([0.0, 100.0, 1000.0, 0.0])
    assert out["err_mstl"].tolist() == pytest.approx([0.0, 100.0, 1100.0, 100.0])
    assert pd.isna(out.loc[0, "err_mstl_deriv"])
    assert out["err_mstl_deriv"].iloc[1:].tolist() == pytest.approx([100.0, 1000.0, 1000.0])
    for col in ("ewma_err_j7_effective", "ewma_err_rte", "ewma_err_mstl", "ewma_err_mstl_deriv"):
        assert col in out.columns


@requires_statsforecast
def test_build_residual_features_partition_roundtrip(tmp_path: Path) -> None:
    proc = _synthetic_processed_28d(tmp_path)
    cfg = AppConfig(
        models=ModelsConfig(mstl_season_lengths=[48, 336], ewma_span=2),
        preprocessing=PreprocessingConfig(mstl_robust=True, mstl_use_boxcox=False),
        storage=StorageConfig(data_dir=tmp_path),
    )
    res = build_residual_features(proc, config=cfg)
    out_root = tmp_path / "processed" / "level=national_residuals"
    write_processed_partitions(res, out_root)
    reloaded = read_processed_partitions(out_root)
    assert len(reloaded) == len(res)
    assert "ewma_err_mstl_deriv" in reloaded.columns


def test_inverse_boxcox_roundtrip() -> None:
    z = (np.power(50000.0, 0.19) - 1.0) / 0.19
    assert float(inverse_boxcox(np.array([z]), 0.19)[0]) == pytest.approx(50000.0)
    assert float(inverse_boxcox(np.array([np.log(50000.0)]), 0.0)[0]) == pytest.approx(50000.0)


def test_extract_mstl_components_empty_df() -> None:
    empty = pd.DataFrame(columns=["unique_id", "ds", "y"])
    out = extract_mstl_components(empty, level=99)
    for col in ("y_hat_mstl", "mstl_lo_99", "mstl_hi_99", "mstl_outside_99", "residual_mstl"):
        assert col in out.columns
    assert out.empty


def test_build_residual_features_partition_roundtrip_stubbed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = _synthetic_processed_28d(tmp_path).iloc[:96].copy()

    def _fake_mstl_chunk(
        chunk_df: pd.DataFrame,
        season_lengths: list[int],
        freq: str,
        level: int,
        robust: bool,
        stl_jump: int,
        use_boxcox: bool,
        boxcox_lambda: float,
    ) -> pd.DataFrame:
        out = chunk_df.copy()
        out["y_hat_mstl"] = out["y"].astype("float64") - 100.0
        out[f"mstl_lo_{level}"] = out["y_hat_mstl"] - 500.0
        out[f"mstl_hi_{level}"] = out["y_hat_mstl"] + 500.0
        out[f"mstl_outside_{level}"] = False
        out["residual_mstl"] = 100.0
        return out

    monkeypatch.setattr("anomalies_elec.features.residuals._fit_single_mstl_chunk", _fake_mstl_chunk)

    cfg = AppConfig(
        models=ModelsConfig(mstl_season_lengths=[48, 336], ewma_span=2),
        preprocessing=PreprocessingConfig(mstl_robust=True, mstl_use_boxcox=False),
        storage=StorageConfig(data_dir=tmp_path),
    )
    res = build_residual_features(proc, config=cfg)
    out_root = tmp_path / "processed" / "level=national_residuals"
    write_processed_partitions(res, out_root)
    reloaded = read_processed_partitions(out_root)
    assert len(reloaded) == len(res)
    for col in (
        "err_j7_effective",
        "err_rte",
        "err_mstl",
        "err_mstl_deriv",
        "ewma_err_j7_effective",
        "ewma_err_rte",
        "ewma_err_mstl",
        "ewma_err_mstl_deriv",
    ):
        assert col in reloaded.columns
