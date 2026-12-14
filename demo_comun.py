"""Prueba de punta a punta de common/: cargar -> tokens -> LOMO -> evaluar con un piso léxico.

Uso:
  python demo_comun.py data/dev_release.jsonl [data/dev_release.json]
  python demo_comun.py data/dev_release.jsonl --tokenizer microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fullmed
Sin --tokenizer entrena un WordPiece local (solo para probar la lógica, no para la tesis).
"""
import argparse

from common.datos import cargar_datos
from common.evaluacion import evaluar, splits_lomo
from common.tokens import tokens


def tokenizer_local(df):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(list(df["reference"]) + list(df["candidate"]),
                           trainers.WordPieceTrainer(vocab_size=8000,
                                                     special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    tk.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")


def piso_lexico(df):
    """F1 de palabras compartidas entre referencia y candidato. Si un método no supera esto, algo anda mal."""
    out = []
    for ref, cand in zip(df["reference"], df["candidate"]):
        a, b = set(ref.lower().split()), set(cand.lower().split())
        inter = len(a & b)
        out.append(0.0 if inter == 0 else 2 * inter / (len(a) + len(b)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rutas", nargs="+")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max_len", type=int, default=512)
    args = ap.parse_args()

    df = cargar_datos(args.rutas)

    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    else:
        tok = tokenizer_local(df)
    stats, cod = tokens(df, tok, max_len=args.max_len)

    print("\nSplits LOMO:")
    for mod, tr, va in splits_lomo(df):
        print(f"  fuera={mod:4s} train={len(tr)} val={len(va)}")

    print("\nPiso léxico (F1 de palabras):")
    print(evaluar(df["overall"], piso_lexico(df), df["modality"], "piso_lexico").to_string(index=False))
