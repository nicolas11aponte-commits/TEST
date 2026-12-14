"""Carga y validación del dev del reto (dev 1 en .jsonl y dev 2 en .json, con WSI)."""
import json
from pathlib import Path

import pandas as pd

ETIQUETAS = ["overall", "completeness", "correctness", "presentation",
             "same_diagnosis", "safety_risk"]
RANGOS = {"overall": (1, 5), "completeness": (1, 5), "correctness": (1, 5),
          "presentation": (1, 3), "same_diagnosis": (0, 1), "safety_risk": (0, 1)}
OBLIGATORIAS = ["id", "modality", "reference", "candidate"]
CONTEXTO = ["Indication", "StudyDescription", "Comparison"]


def _leer_registros(ruta: Path) -> list[dict]:
    """Devuelve una lista de dicts sin importar si el archivo es .jsonl o .json."""
    texto = ruta.read_text(encoding="utf-8")
    if ruta.suffix == ".jsonl":
        return [json.loads(l) for l in texto.splitlines() if l.strip()]

    contenido = json.loads(texto)
    if isinstance(contenido, list):
        return contenido
    if isinstance(contenido, dict):
        # Formatos posibles: {"data": [...]} o {"WSI": [...], "CT": [...]}
        if "data" in contenido and isinstance(contenido["data"], list):
            return contenido["data"]
        registros = []
        for modalidad, filas in contenido.items():
            if isinstance(filas, list):
                for f in filas:
                    f.setdefault("modality", modalidad)
                    registros.append(f)
        if registros:
            return registros
    raise ValueError(f"Formato no reconocido en {ruta.name}: revisar la estructura del JSON")


def cargar_datos(rutas, modalidades=None, exigir_etiquetas=True, verbose=True) -> pd.DataFrame:
    """Carga uno o varios archivos del reto en un solo DataFrame limpio.

    rutas: ruta o lista de rutas (.json / .jsonl). Permite juntar dev 1 y dev 2.
    modalidades: lista opcional para filtrar, p. ej. ["CT", "MRI"].
    exigir_etiquetas: False para el test, que no trae puntajes.
    """
    rutas = [rutas] if isinstance(rutas, (str, Path)) else rutas
    registros = []
    for r in rutas:
        r = Path(r)
        filas = _leer_registros(r)
        for f in filas:
            f["archivo_origen"] = r.name
        registros.extend(filas)

    df = pd.DataFrame(registros)

    faltan = [c for c in OBLIGATORIAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas obligatorias: {faltan}")

    # Texto: sin None, sin espacios sobrantes. El contexto clínico se conserva vacío si no viene.
    for c in ["reference", "candidate"] + CONTEXTO:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str).str.strip()
        df.loc[df[c].isin(["None", "nan"]), c] = ""

    df["modality"] = df["modality"].astype(str).str.strip().str.upper()

    vacios = df[(df["reference"] == "") | (df["candidate"] == "")]
    if len(vacios):
        raise ValueError(f"{len(vacios)} pares con referencia o candidato vacío: {vacios['id'].tolist()[:5]}")

    # Si el mismo id viene en dev 1 y dev 2 se deja la última versión.
    duplicados = df["id"].duplicated(keep="last").sum()
    df = df.drop_duplicates("id", keep="last")

    if exigir_etiquetas:
        faltan_et = [c for c in ETIQUETAS if c not in df.columns]
        if faltan_et:
            raise ValueError(f"Faltan etiquetas: {faltan_et}")
        for c in ETIQUETAS:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
            lo, hi = RANGOS[c]
            fuera = df[c].notna() & ~df[c].between(lo, hi)
            if fuera.any():
                raise ValueError(f"{c}: {fuera.sum()} valores fuera de [{lo}, {hi}]")
        sin_overall = df["overall"].isna().sum()
        if sin_overall:
            raise ValueError(f"{sin_overall} pares sin 'overall', que es la etiqueta del ranking")

    if modalidades:
        df = df[df["modality"].isin([m.upper() for m in modalidades])]

    df = df.reset_index(drop=True)

    if verbose:
        print(f"{len(df)} pares | duplicados descartados: {duplicados}")
        print(df["modality"].value_counts().to_string())
        if exigir_etiquetas:
            print("\nMedia de overall por modalidad:")
            print(df.groupby("modality")["overall"].mean().round(2).to_string())
    return df
