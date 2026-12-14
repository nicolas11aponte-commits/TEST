"""Solución 1 de la rama A: features del par + regresor, validado leave-one-modality-out.

Uso:
  # Prueba local sin GPU (embeddings TF-IDF):
  python -m rama_a.entrenar data/dev_release.jsonl --embedder tfidf
  # Versión real (Colab con GPU):
  python -m rama_a.entrenar data/dev_release.jsonl --embedder thomas-sounack/BioClinical-ModernBERT-base
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.datos import cargar_datos
from common.evaluacion import evaluar, splits_lomo
from rama_a.features import embeber, embeber_tfidf, features_par, features_superficie


def construir_X(df, embedder, cache_dir="cache"):
    """Matriz de features. Los embeddings se guardan en disco para no recalcularlos en cada prueba."""
    sup = features_superficie(df)
    if embedder == "ninguno":
        return sup.to_numpy(), list(sup.columns)

    nombre = embedder.replace("/", "__")
    cache = Path(cache_dir) / f"emb_{nombre}_{len(df)}.npz"
    if cache.exists():
        z = np.load(cache)
        E_ref, E_cand = z["ref"], z["cand"]
    else:
        if embedder == "tfidf":
            E_ref, E_cand = embeber_tfidf(df["reference"], df["candidate"])
        else:
            E_ref = embeber(df["reference"].tolist(), embedder)
            E_cand = embeber(df["candidate"].tolist(), embedder)
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, ref=E_ref, cand=E_cand)

    par = features_par(E_ref, E_cand)
    X = np.hstack([sup.to_numpy(), par])
    cols = list(sup.columns) + [f"emb_{i}" for i in range(par.shape[1])]
    return X, cols


def modelos():
    return {
        # Ridge: lineal y regularizado. Con 300 ejemplos de entrenamiento es el candidato más seguro.
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
        # MLP pequeño con early stopping. Si no le gana a Ridge, todavía no hay datos para él.
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64,), alpha=1.0, early_stopping=True,
            validation_fraction=0.15, max_iter=500, random_state=42)),
    }


def validar_lomo(df, X, nombre_exp):
    """Entrena con 3 modalidades y predice la cuarta, para cada modalidad. Devuelve predicciones fuera de muestra."""
    y = df["overall"].astype(float).to_numpy()
    resultados, predicciones = [], {}
    for nombre, plantilla in modelos().items():
        pred = np.zeros(len(df))
        for mod, tr, va in splits_lomo(df):
            m = clone(plantilla)
            m.fit(X[tr], y[tr])
            pred[va] = m.predict(X[va])
        predicciones[nombre] = pred
        resultados.append(evaluar(y, pred, df["modality"], f"{nombre_exp}+{nombre}"))
    return pd.concat(resultados), predicciones


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rutas", nargs="+")
    ap.add_argument("--embedder", default="tfidf",
                    help="'tfidf', 'ninguno' o un encoder de la whitelist")
    args = ap.parse_args()

    df = cargar_datos(args.rutas, verbose=False)
    y = df["overall"].astype(float).to_numpy()

    tablas = []
    # Ablación: solo superficie vs superficie + embeddings. Así se ve cuánto aporta el encoder.
    for emb in ["ninguno", args.embedder]:
        X, cols = construir_X(df, emb)
        tabla, _ = validar_lomo(df, X, emb.split("/")[-1])
        tablas.append(tabla)

    res = pd.concat(tablas)
    pivote = res.pivot(index="modelo", columns="modality", values="tau")
    print("\nKendall τ fuera de muestra (LOMO):")
    print(pivote[["GLOBAL"] + sorted(c for c in pivote.columns if c != "GLOBAL")].to_string())

    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/rama_a_solucion1.csv", index=False)
