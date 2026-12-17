"""Injection d'anomalies synthétiques dans une série de consommation (SCRUM-27)."""

import pandas as pd


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Copie la série et ajoute les colonnes de « vérité » si elles n'existent pas encore."""
    out = df.copy()
    if "is_true_anomaly" not in out.columns:
        out["is_true_anomaly"] = False
        out["anomaly_type"] = pd.Series([None] * len(out), index=out.index, dtype=object)
    return out


def inject_spike(df: pd.DataFrame, start: int, n_steps: int, magnitude: float) -> pd.DataFrame:
    """Ajoute `magnitude` MW à `n_steps` pas consécutifs, à partir de la position `start`.

    Une valeur négative de `magnitude` crée un creux au lieu d'un pic.
    """
    if start < 0 or n_steps < 1 or start + n_steps > len(df):
        raise ValueError("La fenêtre de l'anomalie sort de la série.")

    out = _prepare(df)
    rows = out.index[start : start + n_steps]
    out.loc[rows, "y"] += magnitude
    out.loc[rows, "is_true_anomaly"] = True
    out.loc[rows, "anomaly_type"] = "spike" if magnitude >= 0 else "dip"
    return out
