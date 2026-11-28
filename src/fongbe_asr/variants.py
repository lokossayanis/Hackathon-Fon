"""Variantes de données pour l'A/B de l'issue #9 : les 198 h aux tons incertains aident-elles ou polluent-elles ?

Toutes les variantes partagent **le même sous-ensemble fiable** (A) et **le même sous-ensemble incertain** (U), tirés
une fois avec une seed : la seule différence entre deux variantes est ce qu'on teste.

| Variante              | Contenu                                    | Question                                  |
|-----------------------|--------------------------------------------|-------------------------------------------|
| `A_fiable`            | A (fiable seul, ~20 h)                     | référence                                 |
| `B_incertain`         | A + U (U ~20 h, stratifié par protocole)   | l'incertain aide-t-il, tons compris ?     |
| `C_incertain_masque`  | A + U avec la cible **sans tons**          | aide-t-il les segments si on jette ses tons ? |
| `B_p1`, `B_p2`, `B_p3`| A + U tiré d'un seul protocole (option)    | quel protocole a des tons utilisables ?   |

Lecture : B vs A sur le SER sans tons = apport segmental ; B vs A sur le TER = effet des tons incertains ;
C vs A = apport segmental pur ; B vs C = les tons incertains sont-ils meilleurs que rien ?
"""
from __future__ import annotations

import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "official"))
from normalize import strip_tones  # noqa: E402


def sample_hours(items: list[dict], hours: float, seed: int, stratify: str | None = None) -> list[dict]:
    """Tire ~`hours` heures au hasard (seedé). Avec `stratify`, chaque valeur de la colonne garde sa part d'heures."""
    budget = hours * 3600
    rng = random.Random(seed)
    if not stratify:
        pool = items[:]
        rng.shuffle(pool)
        out, total = [], 0.0
        for u in pool:
            if total >= budget:
                break
            out.append(u)
            total += u["duration"]
        return out
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for u in items:
        groups[str(u.get(stratify, ""))].append(u)
    grand = sum(u["duration"] for u in items) or 1.0
    out = []
    for i, key in enumerate(sorted(groups)):
        g = groups[key]
        share = budget * sum(u["duration"] for u in g) / grand
        out += sample_hours(g, share / 3600, seed + i)
    return out


def mask_tones(u: dict) -> dict:
    """Copie de l'extrait avec une cible sans tons (les tons sur consonne, comme `ń`, restent : ce sont des lettres)."""
    v = dict(u)
    v["target"] = strip_tones(u["target"])
    v["tones_masked"] = True
    return v


def build_variants(train: list[dict], uncertain: list[dict], hours_reliable: float = 20.0,
                   hours_uncertain: float = 20.0, seed: int = 42, per_protocol: bool = False) -> dict[str, list[dict]]:
    """`train` = manifeste train (fiable + Bible) : seule la partie fiable est utilisée, pour que A soit propre."""
    reliable = [u for u in train if u.get("source") == "reliable"]
    a = sample_hours(reliable, hours_reliable, seed)
    unc = sample_hours(uncertain, hours_uncertain, seed + 1000, stratify="protocol")
    variants = {
        "A_fiable": a,
        "B_incertain": a + unc,
        "C_incertain_masque": a + [mask_tones(u) for u in unc],
    }
    if per_protocol:
        for p in sorted({str(u.get("protocol", "")) for u in uncertain}):
            pool = [u for u in uncertain if str(u.get("protocol", "")) == p]
            variants[f"B_{p}"] = a + sample_hours(pool, hours_uncertain, seed + 2000)
    return variants


def summary(items: list[dict]) -> dict:
    by = collections.defaultdict(float)
    for u in items:
        key = u["source"] + (f"_{u['protocol']}" if u.get("protocol") else "") + ("_sans_tons" if u.get("tones_masked") else "")
        by[key] += u["duration"] / 3600
    return {"utterances": len(items), "hours": round(sum(u["duration"] for u in items) / 3600, 2),
            "speakers": len({u["speaker"] for u in items}), "hours_by_part": {k: round(v, 2) for k, v in sorted(by.items())}}
