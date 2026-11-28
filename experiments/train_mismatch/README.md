# Extraits du train à transcription incomplète (#53)

[`excluded_ids.txt`](excluded_ids.txt) liste les identifiants des **154 extraits du train (0,24 %, 0,39 h) sur
63 005** signalés par `scripts/flag_length_mismatch.py`. Le fichier ne contient que des identifiants : ni audio,
ni texte.

L'analyse a été faite le 28/11, en une seule passe locale sur la 3050, avec le professeur relabel2. Elle porte
sur le train de `prepare_data.py` (fiable + religieux, après le filtre CTC #44).

Un extrait est signalé dans deux cas :

- l'hypothèse du professeur a plus de 1,4 fois les syllabes de la référence (56 extraits) ;
- la référence a moins de 2,5 syllabes par seconde de parole (98 extraits).

Répartition : 80 extraits JML et 74 extraits de la Bible. Le total reste sous le garde-fou de 1 % du train fixé
sur #53, on peut donc appliquer le filtre directement.

## Appliquer le filtre

```python
import json
drop = set(open("experiments/train_mismatch/excluded_ids.txt").read().split())
with open("train_clean.jsonl", "w") as out:
    for line in open("manifests/train.jsonl"):
        if json.loads(line)["id"] not in drop:
            out.write(line)
```

La liste n'est valable que pour le train de `prepare_data.py`. Si le manifeste change, il faut relancer
`scripts/flag_length_mismatch.py --parts reliable religious --clean …`.
