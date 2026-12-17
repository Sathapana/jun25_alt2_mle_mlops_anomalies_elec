"""Modèle de « consommation attendue » saisonnier (SCRUM-22) : régression additive à la Prophet.

La consommation attendue est une somme de composantes explicables, apprises par moindres carrés
(régularisation ridge légère, niveau moyen non pénalisé) sur les `train_years` dernières années :

    y_hat = profil (pas horaire local x type de jour)    # 5 types : lun, mar-jeu, ven, sam, dim/férié
          + pas horaire x HDD + pas horaire x CDD        # le froid pèse plus à 19 h qu'à 3 h
          + Fourier annuel (ordre 1 par pas horaire)     # durée du jour, habitudes saisonnières
          + jour férié, pont, vacances scolaires x type de jour
          + correction de niveau                         # médiane des résidus des jours précédents (causale)

Pourquoi pas MSTL : en hors échantillon (prévision du jour J à partir des jours < J), MSTL + température
donnait une MAE ~3 fois supérieure à la prévision RTE sur la vague de froid de 2012 ; cette régression
s'en approche (voir `docs/modele-consommation-attendue.md`).

Usage CLI :
    uv run python -m anomalies_elec.models.expected_consumption           # entraîne jusqu'à la dernière date
    uv run python -m anomalies_elec.models.expected_consumption --train-end 2024-12-31
    uv run python -m anomalies_elec.models.expected_consumption --backtest 2025-01-01 2025-12-31
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anomalies_elec.config import AppConfig, ExpectedModelConfig, load_config
from anomalies_elec.features.preprocess import read_processed_partitions

logger = logging.getLogger(__name__)

MODEL_NAME = "expected_consumption"
FORMAT_VERSION = 1
ARTIFACT_FILE = "expected_consumption.json"

# `day_of_week_effective` (calendrier P1) : 0 = lundi ... 6 = dimanche ; fériés -> 6, ponts -> 5.
# Regroupement en 5 types de jour au profil distinct.
DAY_TYPE_OF_WEEKDAY = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4}
N_DAY_TYPES = 5

FEATURE_COLUMNS = (
    "day_of_week_effective",
    "is_holiday_fr",
    "is_bridge_day",
    "school_holiday_weight",
    "hdd",
    "cdd",
)


MIN_TRAIN_DAYS = 365


class InSampleWarning(UserWarning):
    """Prédiction sur une période qui recouvre la fenêtre d'entraînement (résidus optimistes)."""


class ShortTrainingWarning(UserWarning):
    """Fenêtre d'entraînement trop courte pour identifier la saisonnalité annuelle."""


def _freq_minutes(freq: str) -> int:
    minutes = int(pd.Timedelta(freq).total_seconds() // 60)
    if minutes <= 0 or 1440 % minutes != 0:
        raise ValueError(f"Pas de temps non supporté : {freq}")
    return minutes


class ExpectedConsumptionModel:
    """Régression additive « consommation attendue » ; même interface `compute_residuals` que les baselines."""

    name: str = "expected_model"

    def __init__(
        self,
        freq: str = "30min",
        timezone: str = "Europe/Paris",
        fourier_order: int = 3,
        ridge_alpha: float = 1.0,
        level_correction_days: int = 7,
    ) -> None:
        if fourier_order < 1:
            raise ValueError("`fourier_order` doit être >= 1.")
        self.freq = freq
        self.timezone = timezone
        self.fourier_order = fourier_order
        self.ridge_alpha = ridge_alpha
        self.level_correction_days = level_correction_days
        self.step_minutes = _freq_minutes(freq)
        self.steps_per_day = 1440 // self.step_minutes
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.train_info_: dict[str, Any] = {}

    @classmethod
    def from_config(cls, cfg: AppConfig) -> ExpectedConsumptionModel:
        em = cfg.expected_model
        return cls(
            freq=cfg.project.freq,
            timezone=cfg.project.timezone,
            fourier_order=em.fourier_order,
            ridge_alpha=em.ridge_alpha,
            level_correction_days=em.level_correction_days,
        )

    # ------------------------------------------------------------------ features
    @property
    def n_features(self) -> int:
        spd = self.steps_per_day
        return N_DAY_TYPES * spd + 2 * spd + 2 * (self.fourier_order - 1) + 2 * spd + 2 + N_DAY_TYPES

    def _check_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in ("ds", *FEATURE_COLUMNS) if c not in df.columns]
        if missing:
            raise ValueError(
                f"Colonnes manquantes pour le modèle de consommation attendue : {missing}. "
                "Utiliser la couche traitée (`features.preprocess`)."
            )

    def _design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Construit la matrice des variables explicatives (une ligne par pas de temps)."""
        n = len(df)
        spd = self.steps_per_day
        rows = np.arange(n)
        local = pd.to_datetime(df["ds"], utc=True).dt.tz_convert(self.timezone)
        slot = ((local.dt.hour * 60 + local.dt.minute) // self.step_minutes).to_numpy(dtype=int)
        day_type = df["day_of_week_effective"].astype(int).map(DAY_TYPE_OF_WEEKDAY).to_numpy(dtype=int)

        def per_slot(values: np.ndarray) -> np.ndarray:
            block = np.zeros((n, spd))
            block[rows, slot] = values
            return block

        def per_day_type(values: np.ndarray) -> np.ndarray:
            block = np.zeros((n, N_DAY_TYPES))
            block[rows, day_type] = values
            return block

        profile = np.zeros((n, N_DAY_TYPES * spd))
        profile[rows, day_type * spd + slot] = 1.0

        # Position dans l'année (heure locale) pour les termes de Fourier annuels
        year_frac = (local.dt.day_of_year.to_numpy() - 1 + local.dt.hour.to_numpy() / 24.0) / 365.25
        global_fourier = [
            f(2.0 * np.pi * k * year_frac) for k in range(2, self.fourier_order + 1) for f in (np.sin, np.cos)
        ]
        blocks = [
            profile,
            per_slot(df["hdd"].to_numpy(dtype=float)),
            per_slot(df["cdd"].to_numpy(dtype=float)),
            np.column_stack(global_fourier) if global_fourier else np.zeros((n, 0)),
            # L'ordre 1 est porté par pas horaire : l'heure du pic du soir suit la durée du jour
            per_slot(np.sin(2.0 * np.pi * year_frac)),
            per_slot(np.cos(2.0 * np.pi * year_frac)),
            df[["is_holiday_fr", "is_bridge_day"]].astype(float).to_numpy(),
            # Vacances scolaires x type de jour : en août la baisse touche les jours ouvrés, pas le dimanche
            per_day_type(df["school_holiday_weight"].astype(float).fillna(0.0).to_numpy()),
        ]
        return np.hstack(blocks)

    # ------------------------------------------------------------------ fit / predict
    def fit(self, df: pd.DataFrame) -> ExpectedConsumptionModel:
        """Ajuste les coefficients sur les points valides (`y` et météo présents, `quality_flag == OK`)."""
        self._check_columns(df)
        valid = df["y"].notna() & df["hdd"].notna() & df["cdd"].notna()
        if "quality_flag" in df.columns:
            valid &= df["quality_flag"] == "OK"
        train = df.loc[valid]
        if len(train) < self.n_features:
            raise ValueError(f"Pas assez de points valides pour l'entraînement : {len(train)} < {self.n_features}.")

        x = self._design_matrix(train)
        y = train["y"].to_numpy(dtype=float)
        # Ridge sans pénaliser le niveau moyen : on centre y et x, l'ordonnée à l'origine est estimée à part.
        # Sinon la pénalité rétrécit le profil (~60 GW) et biaise toute la prévision vers le bas.
        x_mean = x.mean(axis=0)
        y_mean = float(y.mean())
        xc = x - x_mean
        gram = xc.T @ xc + self.ridge_alpha * np.eye(x.shape[1])
        self.coef_ = np.linalg.solve(gram, xc.T @ (y - y_mean))
        self.intercept_ = y_mean - float(x_mean @ self.coef_)

        ds = pd.to_datetime(train["ds"], utc=True)
        if ds.max() - ds.min() < pd.Timedelta(days=MIN_TRAIN_DAYS):
            # Sur moins d'un an, les termes de Fourier annuels se confondent avec une tendance et extrapolent mal
            warnings.warn(
                f"Fenêtre d'entraînement inférieure à {MIN_TRAIN_DAYS} jours : composante annuelle mal identifiée.",
                ShortTrainingWarning,
                stacklevel=2,
            )
        fitted = self.intercept_ + x @ self.coef_
        self.train_info_ = {
            "train_start": ds.min().isoformat(),
            "train_end": ds.max().isoformat(),
            "n_train_points": int(len(train)),
            "train_mae_mw": round(float(np.mean(np.abs(y - fitted))), 2),
        }
        return self

    def _require_fitted(self) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Le modèle n'est pas entraîné : appeler `fit()` ou `load()` d'abord.")
        return self.coef_

    def predict_structural(self, df: pd.DataFrame) -> np.ndarray:
        """Consommation attendue sans correction de niveau ; NaN là où la météo manque."""
        coef = self._require_fitted()
        self._check_columns(df)
        out = np.full(len(df), np.nan)
        has_weather = (df["hdd"].notna() & df["cdd"].notna()).to_numpy()
        if has_weather.any():
            out[has_weather] = self.intercept_ + self._design_matrix(df.loc[has_weather]) @ coef
        n_missing = int((~has_weather).sum())
        if n_missing:
            logger.warning("%d points sans météo (hdd/cdd) : consommation attendue non calculée.", n_missing)
        return out

    def level_correction(self, df: pd.DataFrame, structural: np.ndarray) -> np.ndarray:
        """Correction de niveau strictement causale, par `unique_id`.

        Pour le jour local J : médiane des résidus journaliers moyens des `level_correction_days` jours
        précédents (J exclu). La médiane limite l'effet d'une journée anormale sur les jours suivants.
        """
        if self.level_correction_days <= 0:
            return np.zeros(len(df))

        work = pd.DataFrame(
            {
                "unique_id": df["unique_id"].to_numpy() if "unique_id" in df.columns else "FR",
                "day": pd.to_datetime(df["ds"], utc=True).dt.tz_convert(self.timezone).dt.floor("D").to_numpy(),
                "res": df["y"].to_numpy(dtype=float) - structural,
            }
        )
        if "quality_flag" in df.columns:
            work.loc[(df["quality_flag"] != "OK").to_numpy(), "res"] = np.nan

        corrections = np.zeros(len(df))
        for _, group in work.groupby("unique_id", sort=False):
            daily = group.groupby("day")["res"].mean()
            daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
            prior = daily.shift(1).rolling(self.level_correction_days, min_periods=1).median().fillna(0.0)
            corrections[group.index.to_numpy()] = group["day"].map(prior).fillna(0.0).to_numpy()
        return corrections

    def compute_residuals(self, df: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
        """Ajoute `y_hat`, `y_hat_structural`, `level_correction`, `residual` et `detector_name`.

        `history` : jours qui précèdent `df`, utilisés seulement pour amorcer la correction de niveau
        (absents du résultat). Sans historique, la correction vaut 0 le premier jour de `df`.
        """
        self._require_fitted()
        out = df.sort_values(["unique_id", "ds"]).reset_index(drop=True).copy()
        self._warn_if_in_sample(out)

        if history is not None and not history.empty:
            first_ds = pd.to_datetime(out["ds"], utc=True).min()
            context = history.loc[pd.to_datetime(history["ds"], utc=True) < first_ds]
            work = pd.concat([context, out], ignore_index=True).sort_values(["unique_id", "ds"])
            is_target = np.r_[np.zeros(len(context), dtype=bool), np.ones(len(out), dtype=bool)][work.index]
            work = work.reset_index(drop=True)
        else:
            work = out
            is_target = np.ones(len(out), dtype=bool)

        structural = self.predict_structural(work)
        correction = self.level_correction(work, structural)
        out["y_hat_structural"] = structural[is_target]
        out["level_correction"] = correction[is_target]
        out["y_hat"] = out["y_hat_structural"] + out["level_correction"]
        out["residual"] = out["y"] - out["y_hat"]
        out["detector_name"] = self.name
        return out

    def _warn_if_in_sample(self, df: pd.DataFrame) -> None:
        if not self.train_info_ or df.empty:
            return
        ds = pd.to_datetime(df["ds"], utc=True)
        train_start = pd.Timestamp(self.train_info_["train_start"])
        train_end = pd.Timestamp(self.train_info_["train_end"])
        overlap = int(((ds >= train_start) & (ds <= train_end)).sum())
        if overlap:
            warnings.warn(
                f"{overlap} points recouvrent la fenêtre d'entraînement ({train_start} -> {train_end}) : "
                "résidus dans l'échantillon, donc optimistes.",
                InSampleWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        coef = self._require_fitted()
        return {
            "model": MODEL_NAME,
            "format_version": FORMAT_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "params": {
                "freq": self.freq,
                "timezone": self.timezone,
                "fourier_order": self.fourier_order,
                "ridge_alpha": self.ridge_alpha,
                "level_correction_days": self.level_correction_days,
            },
            "train": self.train_info_,
            "intercept": self.intercept_,
            "coef": [float(c) for c in coef],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExpectedConsumptionModel:
        if payload.get("model") != MODEL_NAME or payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("Artefact incompatible avec ce modèle de consommation attendue.")
        model = cls(**payload["params"])
        coef = np.asarray(payload["coef"], dtype=float)
        if coef.shape != (model.n_features,):
            raise ValueError(f"Nombre de coefficients inattendu : {coef.shape[0]} au lieu de {model.n_features}.")
        model.coef_ = coef
        model.intercept_ = float(payload["intercept"])
        model.train_info_ = dict(payload.get("train", {}))
        return model

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> ExpectedConsumptionModel:
        if not path.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {path}. L'entraîner avec "
                "`uv run python -m anomalies_elec.models.expected_consumption`."
            )
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------- training helpers
def artifact_path(cfg: AppConfig) -> Path:
    return Path(cfg.storage.data_dir) / cfg.storage.models_subdir / ARTIFACT_FILE


def select_training_window(df: pd.DataFrame, train_end: pd.Timestamp, train_years: int) -> pd.DataFrame:
    """Garde les `train_years` années qui précèdent `train_end` (exclu)."""
    ds = pd.to_datetime(df["ds"], utc=True)
    start = train_end - pd.DateOffset(years=train_years)
    return df.loc[(ds >= start) & (ds < train_end)]


def train_model(
    df: pd.DataFrame,
    train_end: pd.Timestamp,
    config: AppConfig,
    em_config: ExpectedModelConfig | None = None,
) -> ExpectedConsumptionModel:
    em = em_config or config.expected_model
    window = select_training_window(df, train_end, em.train_years)
    if window.empty:
        raise ValueError(f"Aucune donnée dans la fenêtre d'entraînement se terminant le {train_end}.")
    return ExpectedConsumptionModel.from_config(config).fit(window)


def residual_metrics(residual: pd.Series) -> dict[str, float | int]:
    r = pd.to_numeric(residual, errors="coerce").dropna()
    if r.empty:
        return {"n": 0, "mae_mw": float("nan"), "bias_mw": float("nan"), "p99_abs_mw": float("nan")}
    return {
        "n": int(len(r)),
        "mae_mw": round(float(r.abs().mean()), 1),
        "bias_mw": round(float(r.mean()), 1),
        "p99_abs_mw": round(float(r.abs().quantile(0.99)), 1),
    }


def backtest(df: pd.DataFrame, test_start: str, test_end: str, config: AppConfig) -> dict[str, Any]:
    """Évaluation hors échantillon : entraînement sur les années qui précèdent `test_start`, test sur
    [`test_start`, `test_end`] (dates locales, incluses), comparé à la prévision RTE du jour J.
    """
    tz = config.project.timezone
    start = pd.Timestamp(test_start, tz=tz).tz_convert("UTC")
    end = (pd.Timestamp(test_end, tz=tz) + pd.Timedelta(days=1)).tz_convert("UTC")
    model = train_model(df, start, config)

    ds = pd.to_datetime(df["ds"], utc=True)
    # Jours précédant la période de test : amorçage de la correction de niveau
    warmup = pd.Timedelta(days=max(model.level_correction_days, 0) + 1)
    scored = model.compute_residuals(
        df.loc[(ds >= start) & (ds < end)],
        history=df.loc[(ds >= start - warmup) & (ds < start)],
    )

    result: dict[str, Any] = {
        "test_period": {"start": test_start, "end": test_end},
        "train": model.train_info_,
        "expected_model": residual_metrics(scored["residual"]),
        "expected_model_no_level_correction": residual_metrics(scored["y"] - scored["y_hat_structural"]),
    }
    if "prevision_j" in scored.columns:
        rte = scored["prevision_j"].where(scored["prevision_j"] > 0)
        result["rte_forecast_j"] = residual_metrics(scored["y"] - rte)
    return result


def load_processed(cfg: AppConfig) -> pd.DataFrame:
    root = Path(cfg.storage.data_dir) / cfg.storage.processed_subdir / cfg.preprocessing.level_subdir
    df = read_processed_partitions(root)
    if df.empty:
        raise FileNotFoundError(f"Aucune donnée traitée dans {root}. Lancer `features.preprocess` d'abord.")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraîne le modèle de consommation attendue (SCRUM-22).")
    parser.add_argument("--train-end", default=None, help="Fin d'entraînement, date locale exclue (défaut : tout)")
    parser.add_argument("--output", type=Path, default=None, help="Chemin de l'artefact JSON")
    parser.add_argument(
        "--backtest",
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Évaluation hors échantillon sur [START, END] (dates locales) au lieu d'entraîner",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config()
    df = load_processed(cfg)

    if args.backtest:
        print(json.dumps(backtest(df, args.backtest[0], args.backtest[1], cfg), indent=2, ensure_ascii=False))
        return 0

    if args.train_end:
        train_end = pd.Timestamp(args.train_end, tz=cfg.project.timezone).tz_convert("UTC")
    else:
        train_end = pd.to_datetime(df["ds"], utc=True).max() + pd.Timedelta(cfg.project.freq)
    model = train_model(df, train_end, cfg)
    path = model.save(args.output or artifact_path(cfg))
    print(json.dumps({"artifact": str(path), **model.train_info_}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
