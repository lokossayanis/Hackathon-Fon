"""Ré-étiquetage des tons de l'incertain par le professeur (issue #13), en gardant ses segments.

L'incertain (196 h, 78 voix) a des segments plutôt bons mais des tons bruités (#9). Au lieu de jeter ses tons ou de
garder ceux de la transcription, on **laisse le professeur choisir les tons, à segments imposés** :

    transcription incertaine  « nǔ e mɛ̌ ɖé »   →  lettres fixées : n u ␣ e ␣ m ɛ ␣ ɖ e
    après chaque voyelle, une case de ton facultative : ∅ ou l'une des 5 marques (bas, haut, descendant, moyen, montant)
    décodage de Viterbi CTC sur ce treillis  →  « nǔ é mɛ ɖé » : les tons les plus probables pour l'audio

Contrairement à la transcription libre du professeur (glouton), ses erreurs de segments ne passent pas dans la
cible : seuls les tons changent. Une consonne qui porte un ton dans la transcription (`ń` syllabique) garde une case
de ton **obligatoire** (le professeur choisit lequel) : la retirer changerait le découpage en syllabes.

Par extrait, on garde de quoi filtrer ensuite (#13 : segments en désaccord → exclure) :
- `ser_free`, `ter_free` : SER segmental et TER entre la transcription libre du professeur et la référence ;
- `tone_changed` : part des cases de ton où le professeur change le ton de la transcription ;
- `conf_mean`, `conf_min` : confiance des tons choisis (pic de probabilité de la marque choisie sur sa plage de
  trames, ou 1 − pic de la meilleure marque si ∅) ;
- `loss_orig`, `loss_relabel` : perte CTC du professeur (par symbole) sur la cible d'origine et sur la nouvelle.
"""
from __future__ import annotations

import math
import unicodedata as ud
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fongbe_asr import omni

TONE_MARKS = ("̀", "́", "̂", "̄", "̌")     # bas, haut, descendant, moyen, montant
VOWELS = frozenset("aeiouɛɔ")
NEG = -1e30


@dataclass
class Lattice:
    """Treillis CTC d'un extrait : cases fixes (une lettre) et cases de ton (5 marques, ∅ si facultative)."""
    slots: list[list[int]]          # ids du vocabulaire autorisés par case
    optional: list[bool]            # la case peut être sautée (∅)
    is_tone: list[bool]
    letters: list[str]              # lettre de la case fixe, "" pour une case de ton
    orig_tone: list[str]            # ton de la transcription (cases de ton), "" sinon


def build_lattice(target: str, vocab: list[str]) -> Lattice:
    index = {t: i for i, t in enumerate(vocab)}
    marks = [index[m] for m in TONE_MARKS]
    units: list[list[str]] = []                    # [lettre, tons d'origine]
    for ch in ud.normalize("NFD", target.strip()):
        if ch in TONE_MARKS:
            if units:
                units[-1][1] += ch
        elif ch in index and ch != omni.BLANK:
            units.append([ch, ""])
    lat = Lattice([], [], [], [], [])
    for ch, tone in units:
        lat.slots.append([index[ch]]); lat.optional.append(False); lat.is_tone.append(False)
        lat.letters.append(ch); lat.orig_tone.append("")
        if ch in VOWELS or tone:
            lat.slots.append(marks); lat.optional.append(ch in VOWELS); lat.is_tone.append(True)
            lat.letters.append(""); lat.orig_tone.append(tone)
    return lat


@dataclass
class States:
    tok: list[int]                  # symbole émis par état
    preds: list[list[int]]          # prédécesseurs (le premier est toujours l'état lui-même)
    slot: list[int]                 # case de l'état (-1 pour un blank)
    alt: list[int]                  # indice de l'alternative dans la case
    init: list[int]
    final: list[int]


def lattice_states(lat: Lattice) -> States:
    """Topologie CTC : blank b_k avant chaque case k (et b_K final), un état par alternative de chaque case.
    Saut d'une case facultative : on passe de la case k−1 (ou de b_{k−1}) directement à la case k+1."""
    K = len(lat.slots)
    st = States([], [], [], [], [], [])
    b, t = [], []
    for k in range(K + 1):
        b.append(len(st.tok)); st.tok.append(0); st.slot.append(-1); st.alt.append(-1); st.preds.append([])
        if k < K:
            t.append([])
            for a, v in enumerate(lat.slots[k]):
                t[k].append(len(st.tok)); st.tok.append(v); st.slot.append(k); st.alt.append(a); st.preds.append([])

    def entries(k: int) -> tuple[list[int], list[int]]:
        """États depuis lesquels on peut entrer dans la case k (blank précédent, case précédente), sauts compris."""
        blanks, toks = [b[k]], []
        j = k - 1
        while j >= 0:
            toks += t[j]
            if not lat.optional[j]:
                break
            blanks.append(b[j]); j -= 1
        return blanks, toks

    for k in range(K + 1):
        blanks, toks = entries(k)
        st.preds[b[k]] = [b[k], *[x for x in blanks if x != b[k]], *toks]
        if k < K:
            for s in t[k]:
                st.preds[s] = [s, *blanks, *[x for x in toks if st.tok[x] != st.tok[s]]]
    st.init = [b[0], *t[0]] if K else [b[0]]
    j = 0
    while j < K and lat.optional[j]:          # cases facultatives en tête (jamais en pratique)
        st.init += [b[j + 1], *t[j + 1]] if j + 1 < K else [b[j + 1]]
        j += 1
    blanks, toks = entries(K)
    st.final = [*blanks, *toks]
    return st


def viterbi(log_probs: torch.Tensor, lengths: torch.Tensor, states: list[States]) -> tuple[list[list[int]], list[float]]:
    """Meilleur chemin CTC pour un batch. log_probs (B, T, V) ; renvoie, par extrait, l'état à chaque trame valide
    et le score du chemin (≤ NEG / 2 : cible trop longue pour l'audio, aucun chemin)."""
    device = log_probs.device
    B, T, _ = log_probs.shape
    S = max(len(s.tok) for s in states)
    P = max(len(p) for s in states for p in s.preds)
    dummy = S                                          # colonne à −∞ pour les prédécesseurs absents
    tok = torch.zeros(B, S, dtype=torch.long)
    preds = torch.full((B, S, P), dummy, dtype=torch.long)
    init = torch.zeros(B, S, dtype=torch.bool)
    final = torch.zeros(B, S, dtype=torch.bool)
    for i, s in enumerate(states):
        n = len(s.tok)
        tok[i, :n] = torch.tensor(s.tok)
        for j, p in enumerate(s.preds):
            preds[i, j, :len(p)] = torch.tensor(p)
        preds[i, n:, 0] = torch.arange(n, S)           # états de remplissage : restent sur place
        init[i, s.init] = True
        final[i, s.final] = True
    tok, preds, init, final = tok.to(device), preds.to(device), init.to(device), final.to(device)
    valid = torch.arange(S, device=device)[None] < torch.tensor([len(s.tok) for s in states], device=device)[:, None]
    lp = log_probs.float()
    em = lp.gather(2, tok[:, None, :].expand(B, T, S))              # (B, T, S)
    em = em.masked_fill(~valid[:, None, :], NEG)
    delta = torch.where(init, em[:, 0], torch.full_like(em[:, 0], NEG))
    flat = preds.view(B, S * P)
    back = torch.zeros(T, B, S, dtype=torch.uint8, device=device)
    for t_ in range(1, T):
        ext = torch.cat([delta, delta.new_full((B, 1), NEG)], 1)
        cand = ext.gather(1, flat).view(B, S, P)
        best, arg = cand.max(-1)
        live = (t_ < lengths.to(device))[:, None]
        delta = torch.where(live, best + em[:, t_], delta)
        back[t_] = torch.where(live, arg, torch.zeros_like(arg)).to(torch.uint8)
    masked = torch.where(final, delta, torch.full_like(delta, NEG))
    score, end = masked.max(-1)
    back, preds_np, end = back.cpu().numpy(), preds.cpu().numpy(), end.cpu().numpy()
    paths = []
    for i in range(B):
        L = int(lengths[i])
        s = int(end[i])
        path = [0] * L
        for t_ in range(L - 1, -1, -1):
            path[t_] = s
            if t_:
                s = int(preds_np[i, s, back[t_, i, s]])
        paths.append(path)
    return paths, score.cpu().tolist()


def read_path(lat: Lattice, st: States, path: list[int], probs: torch.Tensor, vocab: list[str]) -> dict:
    """Cible ré-étiquetée et confiance des tons à partir du chemin de Viterbi."""
    K = len(lat.slots)
    chosen = [-1] * K
    first = [None] * K
    for f, s in enumerate(path):
        k = st.slot[s]
        if k >= 0:
            chosen[k] = st.alt[s]
            if first[k] is None:
                first[k] = f
    marks = [vocab.index(m) for m in TONE_MARKS]
    out, confs, changed, n_tone = [], [], 0, 0
    T = len(path)
    for k in range(K):
        if not lat.is_tone[k]:
            out.append(lat.letters[k])
            continue
        n_tone += 1
        tone = TONE_MARKS[chosen[k]] if chosen[k] >= 0 else ""
        out.append(tone)
        changed += tone != lat.orig_tone[k]
        start = first[k - 1] if first[k - 1] is not None else 0          # la voyelle porteuse
        nxt = next((first[j] for j in range(k + 1, K) if first[j] is not None and not lat.is_tone[j]), T)
        peak = probs[start:max(nxt, start + 1)][:, marks].max(0).values   # pic de chaque marque sur la plage
        confs.append(float(peak[chosen[k]]) if tone else 1.0 - float(peak.max()))
    return {"target_relabel": ud.normalize("NFD", "".join(out)), "n_tone_slots": n_tone,
            "tone_changed": changed / n_tone if n_tone else 0.0,
            "conf_mean": sum(confs) / len(confs) if confs else 1.0, "conf_min": min(confs) if confs else 1.0}


def ctc_per_symbol(log_probs: torch.Tensor, lengths: torch.Tensor, targets: list[list[int]]) -> list[float]:
    """Perte CTC (somme sur les chemins) divisée par la longueur de la cible."""
    lp = log_probs.float().log_softmax(-1).transpose(0, 1)
    tl = torch.tensor([len(x) for x in targets])
    flat = torch.tensor([i for x in targets for i in x], dtype=torch.long)
    loss = F.ctc_loss(lp, flat.to(lp.device), lengths.to(lp.device), tl.to(lp.device), blank=0,
                      reduction="none", zero_infinity=True)
    return [float(v) / max(1, int(n)) if math.isfinite(float(v)) else float("nan") for v, n in zip(loss.cpu(), tl)]


def relabel_logprobs(log_probs: torch.Tensor, lengths: torch.Tensor, targets: list[str], vocab: list[str],
                     tone_bonus: float = 0.0) -> list[dict]:
    """Cœur du ré-étiquetage sur des log-probabilités déjà calculées (B, T, V) : une ligne de résultats par extrait.
    `tone_bonus` (log-prob ajoutée aux marques de ton pendant le Viterbi seulement) compense la préférence du
    meilleur chemin CTC pour ∅ : une marque doit « gagner » au moins une trame contre le blank pour être émise."""
    from fongbe_asr.tone_analysis import analyse

    lp = log_probs.float().log_softmax(-1)
    lats = [build_lattice(t, vocab) for t in targets]
    sts = [lattice_states(x) for x in lats]
    lp_v = lp
    if tone_bonus:
        lp_v = lp.clone()
        lp_v[..., [vocab.index(m) for m in TONE_MARKS]] += tone_bonus
    paths, scores = viterbi(lp_v, lengths, sts)
    free = [omni.greedy_decode(row[:int(n)].argmax(-1).tolist(), vocab) for row, n in zip(lp.cpu(), lengths)]
    rows = []
    for i, (lat, st, path) in enumerate(zip(lats, sts, paths)):
        if scores[i] <= NEG / 2:                       # aucun chemin : on garde la cible d'origine, signalée
            r = {"target_relabel": ud.normalize("NFD", targets[i].strip()), "n_tone_slots": 0, "tone_changed": 0.0,
                 "conf_mean": 0.0, "conf_min": 0.0, "no_path": True}
        else:
            r = read_path(lat, st, path, lp[i, :int(lengths[i])].exp().cpu(), vocab)
            r["no_path"] = False
        rep = analyse([(targets[i], free[i])])
        r.update({"free": free[i], "ser_free": rep["SER_segmental"], "ter_free": rep["TER_conditional"]})
        rows.append(r)
    loss_o = ctc_per_symbol(lp, lengths, [omni.encode(t, vocab) or [1] for t in targets])
    loss_r = ctc_per_symbol(lp, lengths, [omni.encode(r["target_relabel"], vocab) or [1] for r in rows])
    for r, a, b in zip(rows, loss_o, loss_r):
        r["loss_orig"], r["loss_relabel"] = a, b
    return rows


COLUMNS = ["id", "speaker", "protocol", "duration", "target", "target_relabel", "free", "ser_free", "ter_free",
           "tone_changed", "conf_mean", "conf_min", "n_tone_slots", "loss_orig", "loss_relabel", "no_path"]


def length_batches(durations: list[float], batch_seconds: float, max_batch: int = 64) -> list[list[int]]:
    """Lots d'extraits de durées voisines, (durée max × taille) ≤ batch_seconds."""
    order = sorted(range(len(durations)), key=lambda i: durations[i])
    batches, cur = [], []
    for i in order:
        if cur and (durations[i] * (len(cur) + 1) > batch_seconds or len(cur) >= max_batch):
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def run(model, feature_extractor, rows: list[dict], data_root, vocab: list[str], device: str = "cuda",
        batch_seconds: float = 240.0, dtype=torch.float16, tone_bonus: float = 0.0):
    """Passe le professeur sur des lignes de manifeste (id, audio_path, target, duration…) et ré-étiquette leurs tons.
    Générateur : une ligne de résultats (colonnes COLUMNS) par extrait, lot par lot."""
    from pathlib import Path

    import soundfile as sf

    model.eval()
    root = Path(data_root)
    for b in length_batches([float(r["duration"]) for r in rows], batch_seconds):
        audio = []
        for i in b:
            x, sr = sf.read(root / rows[i]["audio_path"], dtype="float32")
            assert sr == 16000, rows[i]["audio_path"]
            audio.append(x if x.ndim == 1 else x.mean(axis=1))
        feats = {k: v.to(device) for k, v in feature_extractor(audio, sampling_rate=16000, padding=True,
                                                              return_tensors="pt").items()}
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype,
                            enabled=device.startswith("cuda")):
            logits = model(**feats).logits
        mask = model._get_output_attention_mask(feats["padding_mask"], target_length=logits.shape[1])
        res = relabel_logprobs(logits.float(), mask.sum(-1).cpu(), [rows[i]["target"] for i in b], vocab, tone_bonus)
        for i, r in zip(b, res):
            src = rows[i]
            yield {"id": src["id"], "speaker": src.get("speaker", ""), "protocol": src.get("protocol", ""),
                   "duration": src["duration"], "target": src["target"], **r}
