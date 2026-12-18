"""Évaluation d'un détecteur sur des anomalies synthétiques injectées (SCRUM-27).

Usage, depuis la racine du projet :
    uv run python -m anomalies_elec.evaluation.run --detector baseline_rte --start 2025-01-01 --end 2025-06-30

Les données lues sont la couche traitée (`data/processed/level=national/`), produite par
`uv run python -m anomalies_elec.features.preprocess`.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from anomalies_elec.config import AppConfig, load_config, load_reference_events
from anomalies_elec.evaluation.events import evaluate_event_expectations
from anomalies_elec.evaluation.metrics import compute_detection_metrics
from anomalies_elec.evaluation.synthetic import inject_frozen_sensor, inject_level_shift, inject_spike
from anomalies_elec.features.preprocess import read_processed_partitions
from anomalies_elec.pipelines.train_flow import evaluate_detector

# Détecteurs disponibles (voir `evaluate_detector`) ; le modèle Phase 1 (SCRUM-22) s'ajoutera ici.
DETECTORS = ("baseline_j7", "baseline_rte", "mstl")

# Les 4 anomalies injectées à chaque « tour » : (type, durée, amplitude en MW)
ANOMALY_PLAN = [
    ("spike", pd.Timedelta(hours=1), 8000.0),
    ("dip", pd.Timedelta(hours=1), -8000.0),
    ("level_shift", pd.Timedelta(hours=8), -5000.0),
    ("frozen_sensor", pd.Timedelta(hours=2), 0.0),
]


def inject_standard_anomalies(df: pd.DataFrame, warmup_steps: int, rounds: int = 2) -> pd.DataFrame:
    """Injecte `rounds` fois les 4 types d'anomalies, régulièrement espacés après la période de chauffe.

    La période de chauffe (`warmup_steps`, au moins une semaine) reste intacte : la baseline J-7
    a besoin de la semaine précédente pour calculer sa valeur attendue.
    """
    step = pd.to_datetime(df["ds"]).diff().median()
    plan = ANOMALY_PLAN * rounds
    lengths = [max(1, round(duration / step)) for _, duration, _ in plan]

    last_start = len(df) - max(lengths) - 1
    if last_start - warmup_steps < len(plan) * (max(lengths) + 1):
        raise ValueError("Série trop courte pour injecter toutes les anomalies sans chevauchement.")

    starts = np.linspace(warmup_steps, last_start, num=len(plan)).astype(int)
    out = df.reset_index(drop=True)
    for (anomaly_type, _, magnitude), start, n_steps in zip(plan, starts, lengths, strict=True):
        if anomaly_type in ("spike", "dip"):
            out = inject_spike(out, start=int(start), n_steps=n_steps, magnitude=magnitude)
        elif anomaly_type == "level_shift":
            out = inject_level_shift(out, start=int(start), n_steps=n_steps, magnitude=magnitude)
        else:
            out = inject_frozen_sensor(out, start=int(start), n_steps=n_steps)
    return out


def evaluate_on_series(
    df: pd.DataFrame,
    detector_type: str,
    config: AppConfig | None = None,
    events: list[dict] | None = None,
) -> dict:
    """Évalue un détecteur de deux façons :

    1. sur la série avec des anomalies synthétiques injectées → précision, rappel, délai, alertes/semaine ;
    2. sur la série propre (sans injection) → croisement `expected_alert` × alertes des événements de référence.
    """
    if detector_type not in DETECTORS:
        raise ValueError(f"Détecteur inconnu : {detector_type}. Choix possibles : {', '.join(DETECTORS)}")
    cfg = config or load_config()
    catalog = load_reference_events() if events is None else events

    injected = inject_standard_anomalies(df, warmup_steps=cfg.models.weekly_lag_steps)
    scored_injected, _ = evaluate_detector(injected, detector_type=detector_type, config=cfg)
    metrics = compute_detection_metrics(scored_injected)

    # Les vrais événements sont évalués sans anomalies injectées, pour ne pas fausser leurs fenêtres
    scored_clean, _ = evaluate_detector(df, detector_type=detector_type, config=cfg)
    reference_events = evaluate_event_expectations(scored_clean, catalog)

    budget = cfg.models.alert_budget_per_week
    return {
        "detector": detector_type,
        **metrics,
        "alert_budget_per_week": budget,
        "within_alert_budget": bool(metrics["alerts_per_week"] <= budget),
        "reference_events": reference_events,
    }


def load_period(config: AppConfig, start: str, end: str) -> pd.DataFrame:
    """Lit la couche traitée nationale et garde la période [start, end] (dates UTC)."""
    root = Path(config.storage.data_dir) / config.storage.processed_subdir / config.preprocessing.level_subdir
    df = read_processed_partitions(root)
    if df.empty:
        raise FileNotFoundError(f"Aucune donnée traitée dans {root}. Lancer d'abord le prétraitement.")
    ds = pd.to_datetime(df["ds"], utc=True)
    mask = (ds >= pd.Timestamp(start, tz="UTC")) & (ds < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))
    return df.loc[mask].reset_index(drop=True)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Évalue un détecteur sur des anomalies synthétiques.")
    parser.add_argument("--detector", choices=DETECTORS, required=True)
    parser.add_argument("--start", required=True, help="Début de la période de test (AAAA-MM-JJ)")
    parser.add_argument("--end", required=True, help="Fin de la période de test (AAAA-MM-JJ, incluse)")
    parser.add_argument("--output", type=Path, help="Fichier JSON où enregistrer le résultat (optionnel)")
    args = parser.parse_args(argv)

    cfg = load_config()
    result = evaluate_on_series(load_period(cfg, args.start, args.end), args.detector, config=cfg)
    result["period"] = {"start": args.start, "end": args.end}

    # `NaN` n'existe pas en JSON : on écrit `null` (ex. précision sans aucune alerte)
    printable = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in result.items()}
    text = json.dumps(printable, indent=2, ensure_ascii=False, default=str)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
