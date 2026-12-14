"""Modelos permitidos por los organizadores (anuncio dev 2). Usar otro sin permiso = descalificación.

Todo script que cargue un modelo debe llamar validar_modelo(nombre, via) antes de usarlo.
Los patrones son por familia; el nombre exacto del checkpoint se verifica a mano en Hugging Face.
"""
import re

WHITELIST = {
    "api": {
        "openai": [r"gpt-6"],
        "anthropic": [r"claude.*5[.-]5", r"claude-(opus|sonnet|haiku)-5-5"],
        "google": [r"gemini-?4"],
    },
    "vllm": [r"gpt-oss", r"qwen3\.5", r"glm-5\.3-flash", r"kimi-k3",
             r"deepseek-v4\.1-flash", r"gemma", r"medgemma"],
    "transformers": [r"deberta-v3", r"modernbert", r"bioclinical-modernbert",
                     r"pubmedbert", r"biomednlp-biomedbert", r"biomedbert"],
}


def validar_modelo(nombre: str, via: str) -> str:
    """via: 'api', 'vllm' o 'transformers'. Lanza error si el modelo no está permitido por esa vía."""
    n = nombre.lower()
    if via == "api":
        patrones = [p for lista in WHITELIST["api"].values() for p in lista]
    elif via in ("vllm", "transformers"):
        patrones = WHITELIST[via]
    else:
        raise ValueError("via debe ser 'api', 'vllm' o 'transformers'")
    if not any(re.search(p, n) for p in patrones):
        raise ValueError(f"'{nombre}' no está en la whitelist para uso por {via}. "
                         "Pedir permiso a los organizadores antes de usarlo.")
    return nombre


# Decisiones actuales del equipo (cambiar aquí, no en cada script)
ENCODER_PRINCIPAL = "thomas-sounack/BioClinical-ModernBERT-base"  # verificar id exacto en Hugging Face
ENCODER_COMPARACION = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fullmed"  # = PubMedBERT
