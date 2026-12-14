"""Tokenización de referencia y candidato, con fragmentos para reportes largos (CT, MRI)."""
import pandas as pd


def fragmentar(texto: str, tokenizer, max_len: int = 512, stride: int = 64) -> list[list[int]]:
    """Parte un texto en ventanas de max_len tokens que se traslapan stride tokens.

    El traslape evita cortar un hallazgo justo en el borde de una ventana.
    Cada fragmento ya trae sus tokens especiales ([CLS] ... [SEP]).
    """
    cod = tokenizer(
        texto,
        truncation=True,
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        add_special_tokens=True,
    )
    return cod["input_ids"]


def tokens(df: pd.DataFrame, tokenizer, max_len: int = 512, stride: int = 64,
           campos=("reference", "candidate"), verbose=True):
    """Tokeniza cada texto del par por separado (esquema bi-encoder de la rama A).

    Devuelve:
      stats: DataFrame con n_tokens y n_fragmentos por campo, para decidir max_len.
      codificados: dict id -> {campo: [fragmento_1, fragmento_2, ...]}
    """
    filas, codificados = [], {}
    for _, r in df.iterrows():
        fila = {"id": r["id"], "modality": r["modality"]}
        codificados[r["id"]] = {}
        for campo in campos:
            n = len(tokenizer(r[campo], add_special_tokens=True)["input_ids"])
            frags = fragmentar(r[campo], tokenizer, max_len, stride)
            codificados[r["id"]][campo] = frags
            fila[f"{campo}_tokens"] = n
            fila[f"{campo}_fragmentos"] = len(frags)
        filas.append(fila)

    stats = pd.DataFrame(filas)
    if verbose:
        resumen_tokens(stats, max_len, campos)
    return stats, codificados


def resumen_tokens(stats: pd.DataFrame, max_len: int, campos=("reference", "candidate")):
    """Mediana, p95 y máximo de tokens por modalidad, y % de textos que pasan max_len."""
    for campo in campos:
        col = f"{campo}_tokens"
        g = stats.groupby("modality")[col]
        tabla = pd.DataFrame({
            "mediana": g.median(),
            "p95": g.quantile(0.95).round(0),
            "max": g.max(),
            f"% > {max_len}": g.apply(lambda s: round(100 * (s > max_len).mean(), 1)),
        })
        print(f"\n{campo}:")
        print(tabla.to_string())
