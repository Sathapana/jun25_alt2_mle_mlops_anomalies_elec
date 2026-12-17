"""Injection d'anomalies synthétiques dans une série de consommation (SCRUM-27).

Chaque fonction renvoie une copie de la série avec :
- `y` modifié dans la fenêtre de l'anomalie ;
- `is_true_anomaly` (bool) et `anomaly_type` (str) : la « vérité » qui servira à noter le détecteur.
"""

import pandas as pd


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Copie la série et ajoute les colonnes de « vérité » si elles n'existent pas encore."""
    out = df.copy()
    if "is_true_anomaly" not in out.columns:
        out["is_true_anomaly"] = False
        out["anomaly_type"] = pd.Series([None] * len(out), index=out.index, dtype=object)
    return out


def _window(df: pd.DataFrame, start: int, n_steps: int) -> pd.Index:
    """Vérifie que la fenêtre tient dans la série et renvoie les étiquettes des lignes concernées."""
    if start < 0 or n_steps < 1 or start + n_steps > len(df):
        raise ValueError("La fenêtre de l'anomalie sort de la série.")
    return df.index[start : start + n_steps]


def _mark(out: pd.DataFrame, rows: pd.Index, anomaly_type: str) -> None:
    """Note dans les colonnes de vérité que ces lignes contiennent une anomalie de ce type."""
    out.loc[rows, "is_true_anomaly"] = True
    out.loc[rows, "anomaly_type"] = anomaly_type


def inject_spike(df: pd.DataFrame, start: int, n_steps: int, magnitude: float) -> pd.DataFrame:
    """Ajoute `magnitude` MW à `n_steps` pas consécutifs, à partir de la position `start`.

    Une valeur négative de `magnitude` crée un creux au lieu d'un pic.
    """
    rows = _window(df, start, n_steps)
    out = _prepare(df)
    out.loc[rows, "y"] += magnitude
    _mark(out, rows, "spike" if magnitude >= 0 else "dip")
    return out


def inject_level_shift(df: pd.DataFrame, start: int, n_steps: int, magnitude: float) -> pd.DataFrame:
    """Décale tout le niveau de la courbe de `magnitude` MW pendant une longue période (plusieurs heures).

    La forme de la courbe est conservée : seul son niveau monte ou descend (ex. panne régionale).
    """
    rows = _window(df, start, n_steps)
    out = _prepare(df)
    out.loc[rows, "y"] += magnitude
    _mark(out, rows, "level_shift")
    return out


def inject_frozen_sensor(df: pd.DataFrame, start: int, n_steps: int) -> pd.DataFrame:
    """Simule un capteur bloqué : la valeur du pas `start` est répétée sur `n_steps` pas."""
    rows = _window(df, start, n_steps)
    out = _prepare(df)
    out.loc[rows, "y"] = out.loc[rows[0], "y"]
    _mark(out, rows, "frozen_sensor")
    return out
