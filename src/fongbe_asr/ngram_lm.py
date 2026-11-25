"""Modèle de langue n-gram Kneser-Ney modifié interpolé, écrit en ARPA (même estimateur que `lmplz` de KenLM).

Pur Python, sans binaire externe : pratique quand KenLM (qui demande Boost) n'est pas compilable. Le fichier ARPA se
charge ensuite avec le module Python `kenlm` (et donc pyctcdecode). Pas d'élagage : adapté à quelques millions de mots.

Rappels (Chen & Goodman 1998, Heafield et al. 2013) :
- ordre maximal : comptes bruts ; ordres inférieurs : comptes de continuation N1+(• w) (comptes bruts pour les n-grams
  qui commencent par <s>) ;
- 3 décotes D1, D2, D3+ par ordre, estimées sur les comptes de comptes ;
- p(w|h) = (a(hw) - D(a(hw))) / Σ a(h•) + γ(h) p(w|h'), avec γ(h) = (D1 N1(h•) + D2 N2(h•) + D3 N3+(h•)) / Σ a(h•) ;
- unigrammes interpolés avec l'uniforme sur le vocabulaire (<unk> compris) ; en ARPA, poids de repli de h = γ(h).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def _discounts(counts: Counter, order: int) -> tuple[float, float, float]:
    cc = Counter(c for c in counts.values() if c <= 4)
    n1, n2, n3, n4 = (cc.get(i, 0) for i in (1, 2, 3, 4))
    fallback = (0.5, 1.0, 1.5)        # comme `lmplz --discount_fallback`
    if min(n1, n2, n3, n4) == 0:
        print(f"ordre {order} : comptes de comptes {n1, n2, n3, n4} incomplets, décotes de repli {fallback}")
        return fallback
    y = n1 / (n1 + 2 * n2)
    d = (1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3)
    if not all(0 < x < i + 1 for i, x in enumerate(d)):
        print(f"ordre {order} : décotes hors bornes {d}, décotes de repli {fallback}")
        return fallback
    return d


def build_arpa(sentences, order: int, path: Path) -> dict:
    """`sentences` : itérable de listes de mots. Écrit l'ARPA dans `path`, renvoie des statistiques."""
    raw: list[Counter] = [Counter() for _ in range(order + 1)]   # raw[n] : comptes bruts des n-grams
    n_sent = n_tok = 0
    for words in sentences:
        s = [BOS, *words, EOS]
        n_sent += 1
        n_tok += len(words) + 1
        for n in range(1, order + 1):
            for i in range(len(s) - n + 1):
                raw[n][tuple(s[i:i + n])] += 1

    # comptes ajustés : bruts à l'ordre max et pour les n-grams commençant par <s>, continuation sinon
    adj: list[Counter] = [Counter() for _ in range(order + 1)]
    adj[order] = raw[order]
    for n in range(order - 1, 0, -1):
        cont = Counter(g[1:] for g in raw[n + 1])
        a = adj[n]
        for g, c in raw[n].items():
            a[g] = c if g[0] == BOS else cont.get(g, 0)
        for g in list(a):
            if a[g] == 0:          # n'arrive pas en pratique (tout n-gram hors <s> a un prédécesseur), par sécurité
                del a[g]
    del raw

    disc = {n: _discounts(Counter({g: c for g, c in adj[n].items() if g != (BOS,)}), n) for n in range(1, order + 1)}

    # dénominateurs et γ par contexte
    denom: list[dict] = [dict() for _ in range(order + 1)]
    gamma: list[dict] = [dict() for _ in range(order + 1)]
    for n in range(1, order + 1):
        tot, nk = defaultdict(int), defaultdict(lambda: [0, 0, 0])
        for g, c in adj[n].items():
            if g == (BOS,):
                continue
            h = g[:-1]
            tot[h] += c
            nk[h][min(c, 3) - 1] += 1
        d = disc[n]
        for h, t in tot.items():
            denom[n][h] = t
            gamma[n][h] = sum(di * ki for di, ki in zip(d, nk[h])) / t

    vocab = {g[0] for g in adj[1]} | {UNK}
    vocab.discard(BOS)
    uniform = 1.0 / len(vocab)

    prob: list[dict] = [dict() for _ in range(order + 1)]
    d1 = disc[1]
    g0 = gamma[1][()]
    for w in vocab:
        c = adj[1].get((w,), 0)
        u = max(c - _d(d1, c), 0) / denom[1][()] if c else 0.0
        prob[1][(w,)] = u + g0 * uniform
    for n in range(2, order + 1):
        dn = disc[n]
        for g, c in adj[n].items():
            h = g[:-1]
            prob[n][g] = (c - _d(dn, c)) / denom[n][h] + gamma[n][h] * _lower(prob, g[1:])

    lines = {n: [] for n in range(1, order + 1)}
    for n in range(1, order + 1):
        keys = sorted(prob[n]) if n > 1 else sorted(prob[1])
        if n == 1:
            keys = [(BOS,), *keys]
        for g in keys:
            lp = -99.0 if g == (BOS,) else math.log10(prob[n][g])
            bo = gamma[n + 1].get(g) if n < order else None
            lines[n].append(f"{lp:.6f}\t{' '.join(g)}" + (f"\t{math.log10(bo):.6f}" if bo else ""))
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        f.write("\n\\data\\\n")
        for n in range(1, order + 1):
            f.write(f"ngram {n}={len(lines[n])}\n")
        for n in range(1, order + 1):
            f.write(f"\n\\{n}-grams:\n")
            f.write("\n".join(lines[n]) + "\n")
        f.write("\n\\end\\\n")
    return {"sentences": n_sent, "tokens": n_tok, "vocab": len(vocab),
            "ngrams": {n: len(lines[n]) for n in lines}, "discounts": disc,
            "size_mb": round(path.stat().st_size / 1e6, 1)}


def _d(d: tuple[float, float, float], c: int) -> float:
    return d[min(c, 3) - 1]


def _lower(prob: list[dict], g: tuple) -> float:
    """p(w | suffixe de contexte le plus long connu), avec repli : γ ne s'applique qu'en descendant depuis un n-gram absent."""
    n = len(g)
    if g in prob[n]:
        return prob[n][g]
    raise KeyError(g)   # par construction, tout suffixe d'un n-gram ajusté existe à l'ordre inférieur
