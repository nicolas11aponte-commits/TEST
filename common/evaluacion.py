"""Splits leave-one-modality-out y métrica común. Ningún resultado se reporta por fuera de aquí."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def splits_lomo(df: pd.DataFrame):
    """Una partición por modalidad: se entrena con las demás y se valida en la que queda afuera.

    Simula lo que pasa en el test con CT de cabeza y MRI cerebral, que nunca veremos antes.
    """
    for mod in sorted(df["modality"].unique()):
        val = df.index[df["modality"] == mod].to_numpy()
        train = df.index[df["modality"] != mod].to_numpy()
        yield mod, train, val


def evaluar(y_true, y_pred, modalidades=None, nombre="modelo") -> pd.DataFrame:
    """Kendall τ global y por modalidad. y_pred puede ser continuo (0-1 o 1-5)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    filas = [{"modelo": nombre, "modality": "GLOBAL", "n": len(y_true),
              "tau": kendalltau(y_true, y_pred).statistic}]
    if modalidades is not None:
        modalidades = np.asarray(modalidades)
        for m in sorted(set(modalidades)):
            mask = modalidades == m
            filas.append({"modelo": nombre, "modality": m, "n": int(mask.sum()),
                          "tau": kendalltau(y_true[mask], y_pred[mask]).statistic})
    res = pd.DataFrame(filas)
    res["tau"] = res["tau"].round(3)
    return res
