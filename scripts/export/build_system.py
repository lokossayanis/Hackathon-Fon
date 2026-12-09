#!/usr/bin/env python
"""Assemble le dossier livrable `system/` (#19, #21) : tout ce que lit `infer.py`, et rien d'autre.

    python scripts/export/build_system.py --model-dir runs/export_omni --out system \
        --lm-general data/lm/models/general.words.4gram.bin --unigrams-general data/lm/general.unigrams.txt \
        --lm-bible data/lm/models/bible.words.4gram.bin --unigrams-bible data/lm/bible.unigrams.txt \
        --router configs/router.json [--alpha 0.5 --beta 1.0 --beam 32] \
        [--student-dir data/student/onnx/eleve_zipformer_int8 --rescore-weights 1 0.5 --prune-history both]
        [--w2vbert-dir runs/export_w2vbert --general-weights 0.75 0.75 --fp16-conv encode_positions]
        [--lstm-general runs/lstm_lm/general_final.npz --lstm-weight 0.4 --lstm-word-bonus 0]

`--model-dir` est la sortie de `export_omni.py` (model.int8.onnx + vocab.json). Sans LM : décodage glouton. Sans
`--router` : tout passe par le LM général. `--student-dir` ajoute l'élève et le rescorage N-best (#19).
`--w2vbert-dir` (sortie de `export_w2vbert.py`) ajoute le second encodeur sur la route générale seulement (#19, #62) :
général = union des N-best du 300M et du w2v-BERT, rescorés par LM + 0,75 · CTC 300M + 0,75 · CTC w2v-BERT
(`--general-weights`) ; Bible = N-best du 300M, rescoré par LM + 1 · CTC 300M + 0,5 · CTC élève (`--rescore-weights`).
`--fp16-conv encode_positions` stocke en fp16 la convolution de positions du 300M (−16,8 Mo, voir
`fp16_conv_weights.py`) pour tenir sous les 985 Mo avec les deux encodeurs. `--lstm-general` ajoute au rescorage
du général le LM LSTM de mots (#20, `train_lstm_lm.py`) : + 0,4 · log P_LSTM, sans bonus par mot (réglage de la
validation croisée par voix sur la val int8 de pariA_Ar2_w3, 14 plis sur 14). Écrit `system/config.json`
(chemins relatifs) et `system/MANIFEST.json`
(taille et SHA-256 de chaque fichier : la taille totale est celle comptée par measure_frugality).
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("system"))
    ap.add_argument("--lm-general"); ap.add_argument("--unigrams-general")
    ap.add_argument("--lm-bible"); ap.add_argument("--unigrams-bible")
    ap.add_argument("--router")
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--alpha-bible", type=float); ap.add_argument("--beta-bible", type=float)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--max-chunk-s", type=float, default=25.0)
    ap.add_argument("--student-dir", type=Path, help="élève ONNX (#15) : model.int8.onnx + tokens.txt, pour le rescorage")
    ap.add_argument("--rescore-weights", type=float, nargs=2, default=[1.0, 0.5], metavar=("PROF", "ELEVE"))
    ap.add_argument("--nbest", type=int, default=16)
    ap.add_argument("--prune-history", default="both", choices=["both", "true", "false"])
    ap.add_argument("--w2vbert-dir", type=Path, help="w2v-BERT ONNX (#59) : model.int8.onnx + config.json + vocab.json")
    ap.add_argument("--general-weights", type=float, nargs=2, default=[0.75, 0.75], metavar=("PROF", "W2V"))
    ap.add_argument("--fp16-conv", metavar="MOTIF", help="poids de Conv du 300M à stocker en fp16 (ex. encode_positions)")
    ap.add_argument("--lstm-general", type=Path, help="LM LSTM (.npz de train_lstm_lm.py, #20), rescorage du général")
    ap.add_argument("--lstm-weight", type=float, default=0.4)
    ap.add_argument("--lstm-word-bonus", type=float, default=0.0)
    a = ap.parse_args()
    if (a.student_dir or a.w2vbert_dir) and not a.lm_general:
        ap.error("--student-dir / --w2vbert-dir : le rescorage N-best demande un LM (--lm-general)")
    if a.lstm_general and not a.w2vbert_dir:
        ap.error("--lstm-general : prévu pour le système à deux encodeurs (rescorage par route, --w2vbert-dir)")

    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    copy = lambda src, name: shutil.copy(src, a.out / name) and name  # noqa: E731
    if a.fp16_conv:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fp16_conv_weights import convert
        if not convert(a.model_dir / "model.int8.onnx", a.out / "model.int8.onnx", only=a.fp16_conv):
            ap.error(f"--fp16-conv {a.fp16_conv} : aucun poids de convolution fp32 ne correspond")
    cfg = {"model": "model.int8.onnx" if a.fp16_conv else copy(a.model_dir / "model.int8.onnx", "model.int8.onnx"),
           "vocab": copy(a.model_dir / "vocab.json", "vocab.json"),
           "frontend": "raw", "max_chunk_s": a.max_chunk_s, "decoder": {"type": "greedy"}}
    if a.lm_general:
        lm = {"general": {"path": copy(a.lm_general, "lm_general.bin"), "alpha": a.alpha, "beta": a.beta}}
        if a.unigrams_general:
            lm["general"]["unigrams"] = copy(a.unigrams_general, "unigrams_general.txt")
        if a.lm_bible:
            lm["bible"] = {"path": copy(a.lm_bible, "lm_bible.bin"),
                           "alpha": a.alpha_bible if a.alpha_bible is not None else a.alpha,
                           "beta": a.beta_bible if a.beta_bible is not None else a.beta}
            if a.unigrams_bible:
                lm["bible"]["unigrams"] = copy(a.unigrams_bible, "unigrams_bible.txt")
        cfg["decoder"] = {"type": "pyctcdecode", "beam": a.beam, "lm": lm}
    if a.router:
        cfg["router"] = {"weights": copy(a.router, "router.json")}
    if a.student_dir:
        cfg["student"] = {"model": copy(a.student_dir / "model.int8.onnx", "student.int8.onnx"),
                          "tokens": copy(a.student_dir / "tokens.txt", "student_tokens.txt"), "frontend": "fbank"}
        ph = {"true": True, "false": False}.get(a.prune_history, a.prune_history)
        cfg["decoder"]["rescore"] = {"nbest": a.nbest, "weights": a.rescore_weights, "prune_history": ph}
    if a.w2vbert_dir:
        wcfg = json.loads((a.w2vbert_dir / "config.json").read_text(encoding="utf-8"))
        if (a.w2vbert_dir / "vocab.json").read_bytes() != (a.model_dir / "vocab.json").read_bytes():
            ap.error("--w2vbert-dir : vocabulaire différent de celui du 300M (le rescorage suppose le même ordre)")
        cfg["w2vbert"] = {"model": copy(a.w2vbert_dir / "model.int8.onnx", "w2vbert.int8.onnx"),
                          "padding_value": wcfg["padding_value"], "max_chunk_s": wcfg["max_chunk_s"]}
        ph = {"true": True, "false": False}.get(a.prune_history, a.prune_history)
        bible = {"nbest_from": ["main"], "weights": {"main": a.rescore_weights[0]}}
        if a.student_dir:
            bible["weights"]["student"] = a.rescore_weights[1]
        cfg["decoder"]["rescore"] = {"nbest": a.nbest, "prune_history": ph, "routes": {
            "general": {"nbest_from": ["main", "w2vbert"],
                        "weights": {"main": a.general_weights[0], "w2vbert": a.general_weights[1]}},
            "bible": bible}}
        if a.lstm_general:
            cfg["decoder"]["rescore"]["routes"]["general"]["lstm"] = {
                "path": copy(a.lstm_general, "lstm_general.npz"), "weight": a.lstm_weight,
                "word_bonus": a.lstm_word_bonus}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")

    files = {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)} for f in sorted(a.out.iterdir())}
    total = sum(v["bytes"] for v in files.values())
    (a.out / "MANIFEST.json").write_text(json.dumps({"total_mb": round(total / 1e6, 1), "files": files}, indent=1),
                                         encoding="utf-8")
    print(f"{a.out} : {len(files)} fichiers, {total / 1e6:.1f} Mo (limite 1000 Mo)")


if __name__ == "__main__":
    main()
