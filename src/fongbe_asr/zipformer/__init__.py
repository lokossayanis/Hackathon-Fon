"""Encodeur Zipformer2 d'icefall (k2-fsa), copié pour l'élève compact (#15).

Origine : https://github.com/k2-fsa/icefall, commit 9d3e1aed30398d2ed13bac9e8ad9cd80537ec2f2,
dossier egs/librispeech/ASR/zipformer/. Licence Apache-2.0 (voir LICENSE dans ce dossier).

Modifications par rapport à l'original (seulement les imports) :
  - imports relatifs entre les fichiers du paquet ;
  - `k2` (activations SwooshL/SwooshR), `icefall.utils.torch_autocast` et `lhotse.utils.fix_random_seed`
    remplacés par `_compat.py`, en PyTorch pur, pour tourner avec torch 2.15 sans k2 ni lhotse.

Le reste des fichiers est inchangé ; notre code est dans `fongbe_asr.student`.
"""
