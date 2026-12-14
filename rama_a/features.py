"""Features de cada par (referencia, candidato) para la rama A.

Tres bloques:
  1. Semánticos: embeddings del encoder para referencia y candidato, combinados.
  2. Superficie: longitud, palabras compartidas, números, negaciones.
  3. (Después) VERT: conteos de error a-f y puntaje del LLM juez.
"""
import re

import numpy as np
import pandas as pd

from common.whitelist import validar_modelo

NEGACIONES = r"\b(no|not|without|negative|absent|free of|unremarkable|normal)\b"


# ---------- 1. Embeddings ----------

def embeber(textos, modelo_id, max_len=8192, batch=8, device=None):
    """Embedding por texto = promedio de los vectores de sus tokens (mean pooling).

    Con BioClinical ModernBERT (8192 tokens) ningún reporte del dev se corta.
    Con PubMedBERT usar max_len=512: los textos más largos se truncan.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    validar_modelo(modelo_id, "transformers")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(modelo_id)
    modelo = AutoModel.from_pretrained(modelo_id).to(device).eval()

    salida = []
    with torch.no_grad():
        for i in range(0, len(textos), batch):
            lote = tok(list(textos[i:i + batch]), padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt").to(device)
            h = modelo(**lote).last_hidden_state                  # (b, tokens, dim)
            mascara = lote["attention_mask"].unsqueeze(-1).float()
            vec = (h * mascara).sum(1) / mascara.sum(1)          # ignora el padding
            salida.append(vec.cpu().numpy())
    return np.vstack(salida)


def embeber_tfidf(textos_ref, textos_cand, dim=128):
    """Sustituto sin red neuronal para probar el flujo donde no hay GPU ni descarga de modelos."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(list(textos_ref) + list(textos_cand))
    Z = TruncatedSVD(dim, random_state=42).fit_transform(X)
    n = len(textos_ref)
    return Z[:n], Z[n:]


def features_par(E_ref, E_cand):
    """Combina los dos embeddings sin depender del orden: |diferencia|, producto y coseno."""
    norma = np.linalg.norm(E_ref, axis=1) * np.linalg.norm(E_cand, axis=1) + 1e-9
    coseno = (E_ref * E_cand).sum(1) / norma
    return np.hstack([np.abs(E_ref - E_cand), E_ref * E_cand, coseno[:, None]])


# ---------- 2. Superficie ----------

def _palabras(t):
    return set(re.findall(r"[a-z]+", t.lower()))


def _numeros(t):
    # Medidas y niveles: "1.5 cm", "L4-L5", "60%". Si el candidato cambia un número, suele ser error clínico.
    return set(re.findall(r"\d+(?:\.\d+)?", t))


def _f1(a, b):
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return 0.0 if inter == 0 else 2 * inter / (len(a) + len(b))


def features_superficie(df: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for ref, cand in zip(df["reference"], df["candidate"]):
        lr, lc = len(ref.split()), len(cand.split())
        pr, pc = _palabras(ref), _palabras(cand)
        nr, nc = _numeros(ref), _numeros(cand)
        neg_r = len(re.findall(NEGACIONES, ref.lower()))
        neg_c = len(re.findall(NEGACIONES, cand.lower()))
        filas.append({
            "log_len_ref": np.log1p(lr),
            "ratio_len": lc / max(lr, 1),
            "f1_palabras": _f1(pr, pc),
            "cobertura_ref": len(pr & pc) / max(len(pr), 1),    # cuánto de la referencia aparece (≈ completitud)
            "precision_cand": len(pr & pc) / max(len(pc), 1),   # cuánto del candidato está respaldado (≈ corrección)
            "f1_numeros": _f1(nr, nc),
            "dif_negaciones": abs(neg_r - neg_c) / max(neg_r + neg_c, 1),
        })
    return pd.DataFrame(filas)
