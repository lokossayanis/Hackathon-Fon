# Solution summary — Frugal Tonal ASR for Fongbe

Team submission scored **0.078186** on the public leaderboard (delivered system, int8, 1 CPU thread).
Everything below runs offline on one x86 CPU thread, with no external text or audio beyond the competition data.

## 1. System at a glance

| | Value | Limit |
|---|---|---|
| Total size of `system/` (weights + LMs + configs) | 982.9 MB | ≤ 1000 MB |
| Real-time factor, loading included (300 test clips, 1 thread) | 0.378 | ≤ 1 |
| Peak RAM (worst case: 20 longest clips) | 1.36 GB | ≤ 2 GB |
| Offline / deterministic | yes / yes | |

Command (as expected by `official/measure_frugality.py`):

```bash
python infer.py --csv {csv} --root {root} --output {output} --config system/config.json --format submission
```

The Docker image is described in `docker/Dockerfile` (base image pinned by digest, no torch at inference).

## 2. Pipeline

```
WAV 16 kHz ─► router (Bible reader detector) ─┬─ general route ─► 300M CTC ─┐
                                              │                  w2v-BERT CTC ┴─► beam + word 4-gram LM (each model) ─► union of N-best ─► rescoring
                                              └─ Bible route ───► 300M CTC ─► beam + Bible 4-gram LM ─► N-best ─► rescoring with the student CTC
```

1. **Router** (`configs/router.json`): a small classifier that detects the single reader of the religious recordings.
   Detected clips use the Bible LM and the Bible rescoring weights; all other clips use the general route.
2. **Acoustic models**: all output CTC log-probabilities over the same 36-symbol character vocabulary (NFD, tone
   diacritics as separate symbols, blank = 0).
   - **Omnilingual ASR CTC-300M**, fine-tuned (two runs with SpecAugment and speed perturbation 0.9/1.0/1.1), then
     **uniform average of the two runs' weights**. Int8 dynamic quantization (ONNX Runtime); the positional convolution
     is stored in fp16.
   - **w2v-BERT 2.0**, fine-tuned with the same augmentation (general route only). Int8.
   - **Student Zipformer2-small CTC** (about 22 M parameters), trained from scratch on the competition data with
     CR-CTC, checkpoint average of epochs 21–30 (Bible route only). Int8.
3. **Decoding**: pyctcdecode beam search (beam 64) with a KenLM word 4-gram per route.
   Long clips are split at the silence closest to 25 s (15 s for w2v-BERT).
4. **N-best rescoring**: each model of the route proposes its N-best (16, union of `prune_history` true/false, duplicates
   removed). Each hypothesis *h* is rescored as
   `score(h) = LM(h) + Σ_m w_m · log P_CTC(h | m)`, with
   - general route: w = 0.75 (300M) and 0.75 (w2v-BERT);
   - Bible route: w = 1.0 (300M) and 0.5 (student).
5. The best hypothesis is written in NFD and syllabified with the official `syllabify.py`.

## 3. Training data

- `Train_reliable.csv` minus the recommended validation voices, plus `Train_religious.csv` minus the Book of Judges
  (kept for validation): 63,007 clips, 137.8 h, ≤ 25 s.
- `Train_uncertain.csv` was **not** used in the delivered system: relabelling it with our own model and filtering it
  gave no gain on unseen voices.
- **Validation**: `recommended_validation = 1` (14 unseen voices, 5.2 h) and the Book of Judges (2.8 h). Main
  figure: 68 % general + 32 % Bible, as in the test. Hyper-parameters were checked by leave-one-voice-out
  cross-validation.
- **Language models**: word 4-grams (KenLM) built only from the transcriptions of the competition CSV files
  (Bible LM: `Train_religious.csv` only). The final LMs used for the test include the validation transcriptions.
- No test audio was used for training or tuning. No external text or audio was used. The public JML corpus was not
  used in any way.

## 4. Validation results (fp32 log-probs, LMs from train only)

| System | val general | val Bible | val mix | Public LB |
|---|---|---|---|---|
| Official baseline (w2v-BERT 2.0, 18 h) | | | ≈ 21 % | |
| 300M fine-tuned, greedy | | | 12.36 % | |
| 300M + LM + student rescoring | 12.07 % | 3.21 % | 9.22 % | 0.0833 |
| **Delivered: two encoders + routing + rescoring** | **11.26 %** | **3.20 %** | **8.58 %** | **0.0778 (fp32) / 0.0782 (int8)** |

End-to-end `infer.py` run on the whole validation (int8, real router): val mix 8.77 %.

## 5. What did not help (tested with a fixed criterion)

CR-CTC on the 300M encoder, model soups of w2v-BERT runs, a learned LightGBM reranker of the N-best, test-time
adaptation (SUTA) of LayerNorm parameters, a repetition-collapse post-processing rule, and the uncertain-tone data.

## 6. External resources and licences

Pretrained starting points: [hf-audio/omniasr-ctc-300m-v2](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2)
(Apache-2.0) and [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0) (MIT). The student has no
external weights (icefall code, Apache-2.0). Full inventory and licences: [`docs/LICENCES.md`](LICENCES.md).

## 7. Isolated encoder

`scripts/export/export_encoder.py` exports the acoustic encoder alone (without the CTC head) for the tone analysis
requested from top-10 teams.
