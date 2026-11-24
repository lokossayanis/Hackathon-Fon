# Pretrained speech encoders / ASR models for frugal tone-marked Fongbe ASR (Zindi)

Research date: 2026-11-22. Licences were checked against the live Hugging Face API (`cardData.license`) on that date unless noted. "Commercial OK" means the licence itself allows commercial use (MIT, Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0). Anything NC is forbidden by the challenge rules.

## 1. Candidate models: size, pretraining coverage, licence, suitability

### Takeaway
The strongest commercially licensed starting point for Fongbe is now **Meta Omnilingual ASR (Nov 2025, Apache-2.0)**. Its supervised training explicitly includes **Fon (fon_Latn, 137.2 h)** plus Ewe, Gen/Mina, Aja, Yoruba and Igbo. It comes as a CTC model at 300M and 1B parameters, and as a bare SSL encoder (omniASR-W2V-300M/1B). **facebook/w2v-bert-2.0 (MIT, ~600M)**, which the official baseline uses, is the next best option, with XLS-R 300M (Apache-2.0) as the classic fallback. MMS, SeamlessM4T-v2, mHuBERT-147, Orange SSA-HuBERT and (most likely) AfriHuBERT are **non-commercial and therefore forbidden**.

### Cited Findings

**Comparison table (licence verified via HF API on 2026-11-22)**

| Model | Params | Pretraining / training coverage relevant to Fon | Licence | Commercial? |
|---|---|---|---|---|
| facebook/omniASR-CTC-300M / -1B (also 3B, 7B) | 325.5M / 975.1M | Supervised on 1,600+ langs. **fon_Latn 137.2 h**, ewe_Latn 133.5 h, gej_Latn (Gen/Mina) 28.7 h, ajg_Latn (Aja) 29.5 h, yor_Latn 828.1 h, ibo_Latn 729.6 h | Apache-2.0 | Yes |
| facebook/omniASR-W2V-300M / -1B (SSL encoders only) | 317.4M / 965.5M | Same pretraining family | Apache-2.0 | Yes |
| facebook/omniASR-LLM-300M…7B | 1.63B–7.8B | Same; LLM decoder | Apache-2.0 | Yes (too big for the 1000 MB cap) |
| facebook/w2v-bert-2.0 (Seamless) | ~600M | Card lists 96 language tags, including yo, ig, ha, sw, wo, ln. **No fon, no ee** in the tag list | MIT | Yes |
| facebook/wav2vec2-xls-r-300m / -1b | 300M / 1B | 126 tags, including yo, ha, sw, ln. No fon, ig or ee | Apache-2.0 | Yes |
| facebook/mms-300m, mms-1b-all | 300M / 1B | 158 tags, including yo, ig, ee, ha, ak, wo (Fon also supported by MMS ASR) | **CC-BY-NC-4.0** | **NO** |
| facebook/seamless-m4t-v2-large | 2.3B | — | **CC-BY-NC-4.0** | **NO** |
| utter-project/mHuBERT-147 | ~95M | 147 langs, including yo, ig, ee, ha, tw | **CC-BY-NC-SA-4.0** | **NO** |
| ajesujoba/AfriHuBERT (n/s/o variants) | ~95M (mHuBERT-147 base) | Continued pretraining on more than 10k h covering 1,230 langs. Tags include **fon**, yor, ibo, ewe, hau, gej | Card says only `license: cc` (unspecified). Base model is CC-BY-NC-SA-4.0 | **Treat as NO** |
| Orange/SSA-HuBERT-base-60k / -V2 / -large-60k / XL-60k | 95M / 316M / ~1B | 60k h across 21 Sub-Saharan langs (Bambara, Hausa, Wolof, Lingala, Mossi…). **No Fon or Gbe** | **CC-BY-NC-4.0** | **NO** |
| KhayaAI w2v-bert-* (DONDO, Jul 2026) | ~600M (w2v-BERT 2.0) | 26 repos: ewe, ada, gaa, nzi, fat (Fante), twi, hau, wol, pcm… No Fon repo | Apache-2.0 (per paper) | Yes |
| UBC-NLP Simba-S / Simba-H … | Simba-H ~94M; Simba-S is SeamlessM4T-v2-based | Fine-tuned on SimbaBench (43 ASR langs) | Card: CC-BY-4.0. **Simba-S inherits from SeamlessM4T-v2 (NC)**, so check before use | Card says yes; base is risky |
| nvidia/parakeet-tdt-0.6b-v3, canary-1b-v2 | 0.6B / 1B | 25 European languages only | CC-BY-4.0 | Yes |
| nvidia/parakeet-tdt_ctc-110m, parakeet-ctc-0.6b | 110M / 600M | English only | CC-BY-4.0 | Yes |
| espnet/owsm_v4_medium_1B, owsm_ctc_v4_1B | ~1B | "multilingual" (OWSM v4 data); Fon coverage not confirmed | CC-BY-4.0 | Yes |
| openai/whisper-small / large-v3-turbo | 244M / 809M | 99 langs; **no Fon**; drops Yoruba diacritics | Apache-2.0 / MIT | Yes |
| moonshine-ai/moonshine-tiny / -base | ~27M / ~61M | English only | MIT | Yes |
| moonshine-ai/moonshine-tiny-ko (and other non-English variants) | ~27M | Korean | `other` (custom community licence) | Check; likely restricted |
| Google USM | 2B | 300+ langs | Weights not publicly released (HF `google/usm` inaccessible) | Not available |

Sources:
- Licence, language tags and params come from the HF API / model cards: [w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0), [xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m), [xls-r-1b](https://huggingface.co/facebook/wav2vec2-xls-r-1b), [mms-300m](https://huggingface.co/facebook/mms-300m), [mms-1b-all](https://huggingface.co/facebook/mms-1b-all), [seamless-m4t-v2-large](https://huggingface.co/facebook/seamless-m4t-v2-large), [mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147), [AfriHuBERT](https://huggingface.co/ajesujoba/AfriHuBERT), [Orange SSA-HuBERT-base-60k](https://huggingface.co/Orange/SSA-HuBERT-base-60k), [Orange SSA-HuBERT-large-60k](https://huggingface.co/Orange/SSA-HuBERT-large-60k), [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), [canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2), [parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m), [owsm_v4_medium_1B](https://huggingface.co/espnet/owsm_v4_medium_1B), [owsm_ctc_v4_1B](https://huggingface.co/espnet/owsm_ctc_v4_1B), [whisper-small](https://huggingface.co/openai/whisper-small), [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), [moonshine-tiny](https://huggingface.co/moonshine-ai/moonshine-tiny), [moonshine-tiny-ko](https://huggingface.co/moonshine-ai/moonshine-tiny-ko), [Simba-H](https://huggingface.co/UBC-NLP/Simba-H), [Simba-S](https://huggingface.co/UBC-NLP/Simba-S)
- Omnilingual ASR variants and exact parameter counts: CTC_300M 325,494,996, CTC_1B 975,065,300, W2V_300M 317,390,592, W2V_1B 965,514,752, LLM_300M 1.63B. Model and code are Apache-2.0; the corpus is CC-BY-4.0. Fine-tuning recipe: `workflows/recipes/wav2vec2/asr`. — [omniASR-LLM-7B model card](https://huggingface.co/facebook/omniASR-LLM-7B/blob/main/README.md); [Meta blog](https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition/); [paper arXiv 2511.09690](https://arxiv.org/abs/2511.09690)
- Omnilingual per-language results (7B LLM-ASR): fon_Latn, 137.2 training hours, **CER 1.4**. ewe_Latn 133.5 h, CER 1.0. gej_Latn 28.7 h, CER 4.3. ajg_Latn 29.5 h, CER 6.5. yor_Latn 828.1 h, CER 9.0. ibo_Latn 729.6 h, CER 9.1. fon_Latn, ewe_Latn, gej_Latn, ajg_Latn, yor_Latn and ibo_Latn are all in `lang_ids.py`. — [per_language_results_table_7B_llm_asr.csv](https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv); [lang_ids.py](https://github.com/facebookresearch/omnilingual-asr/blob/main/src/omnilingual_asr/models/wav2vec2_llama/lang_ids.py)
- AfriHuBERT is mHuBERT-147 with continued pretraining (MAFT) on more than 10,000 h of African speech (BibleTTS, Kallaama, MMS Ulab v2, NaijaVoices, NCHLT…). It covers 1,230 languages, of which 1,226 are African. Its card sets `license: cc` with no version, and `base_model` is utter-project/mHuBERT-147. — [AfriHuBERT card](https://huggingface.co/ajesujoba/AfriHuBERT); [Interspeech 2025 paper](https://www.isca-archive.org/interspeech_2025/alabi25_interspeech.html). A follow-up scales HuBERT for African languages to Large and XL — [arXiv 2511.23370](https://arxiv.org/html/2511.23370v1) (licence not checked).
- Orange SSA-HuBERT: trained on about 60,000 h across 21 SSA languages (bam, dyu, fra, ful, ffm, fuh, gux, hau, kin, ktu, lin, lua, mos, mwk, sag, son, swc, swh, taq, wol, dje). The base (0.09B) model is competitive with w2v-bert-51 (0.6B) on ASR. — [SSA-HuBERT card](https://huggingface.co/Orange/SSA-HuBERT-base-60k); [arXiv 2404.02000](https://arxiv.org/pdf/2404.02000)
- DONDO / KhayaAI (Jul 2026): 21 monolingual and 5 multilingual w2v-BERT 2.0 models for 27 varieties (Ghana, Sierra Leone, Nigeria, Senegal, Kenya, Zimbabwe), mostly religious read speech. The multilingual models average 10–13% WER. Weights are Apache-2.0. — [arXiv 2607.21540](https://arxiv.org/abs/2607.21540); [KhayaAI on HF](https://huggingface.co/KhayaAI) (includes `KhayaAI/w2v-bert-ada_ewe_fat_fra_gaa_nzi_twi_en`, a Ewe-containing multilingual checkpoint)
- SimbaBench (EMNLP 2025, UBC-NLP) covers 61 African languages for ASR/TTS/SLID. Of the Simba models, Simba-S (SeamlessM4T-v2-based) was the best ASR model overall; the others are Simba-W (Whisper), Simba-X (wav2vec2), Simba-M (MMS) and Simba-H (HuBERT, ~94M). — [arXiv 2505.18436](https://arxiv.org/abs/2505.18436); [Simba-H card](https://huggingface.co/UBC-NLP/Simba-H/blob/main/README.md)

### Inferences
- **Omnilingual CTC-300M is the top pick.** It is Apache-2.0 and already trained on about 137 h of Fon with tone marks, plus Gbe relatives (Ewe, Gen, Aja). Its 325M parameters come to about 1.3 GB in fp32, about 650 MB in fp16 and about 330 MB in int8, so it fits the 1000 MB cap once quantized or stored in fp16. It is a wav2vec2-style CTC model, so plain CTC fine-tuning with a new tone-marked character/syllable vocab is straightforward. **omniASR-CTC-1B** (~975M params) needs int8 to fit and will probably blow the RTF ≤ 1 limit on one CPU thread.
- **Leakage / overlap risk:** Omnilingual's 137 h of Fon may come partly from the same public sources as the Zindi data (ALFFA, FFSTC, Bible audio). That makes the model more useful, but local validation scores may be inflated. Check this before trusting them.
- **w2v-bert-2.0 (~600M):** about 2.4 GB in fp32, so it needs int8 (~600 MB) to fit. At this size, one CPU thread at RTF ≤ 1 is tight. A distilled or layer-pruned student, or a smaller encoder, is the likely final deployable model.
- **Parakeet/Canary (CC-BY-4.0)** are fine licence-wise but have no African pretraining. Treat them as architecture or initialisation options, for example fine-tuning the English parakeet-tdt_ctc-110m FastConformer with a new tokenizer, rather than as language-transfer donors.
- **Whisper / Moonshine** are a poor fit. Whisper has no Fon and is known to drop diacritics, and autoregressive decoding is expensive on one CPU thread. English Moonshine is MIT but has no relevant pretraining.

### Gaps
- I did not verify RTF of omniASR-CTC-300M or w2v-bert-2.0 on 1 CPU thread; it needs benchmarking.
- Not found: per-language CTC-300M/1B results for Fon. Only the 7B LLM CSV was checked.
- Not confirmed: which Fon sources make up Omnilingual's 137 h (paper appendix not read).
- Not verified: AfriHuBERT's exact licence text. The card says only "cc", so the authors should be asked.
- Not verified: OWSM v4 language list for Fon. k2/icefall Zipformer: the code is Apache-2.0 (general knowledge, not checked here). There is no public African pretrained Zipformer I could confirm, so it would be train-from-scratch.
- Not available: Google USM weights.

## 2. Published ASR results on Fon/Fongbe and related tonal languages

### Takeaway
Fongbe results so far are on small read-speech sets (ALFFA, about 6 h train). The best published number is **9.48% WER / 3.96% CER with tones preserved** (MMS-300M, which is NC). XLS-R-53 reached about 15% WER, and an older Kaldi GMM/HMM system 44%. Tone-mark errors are the dominant residual error. For Yoruba, studies find tone-marked targets substantially harder than unmarked ones, and Whisper drops diacritics.

### Cited Findings
- Adjovi et al. (CMU-Africa, arXiv Jun 2026) fine-tuned **facebook/mms-300m with CTC** on 12.3 h (ALFFA train 5.73 h, Zenodo val 5.11 h, ALFFA test 1.45 h, 2,168 utts). Settings: lr 1e-4, effective batch 64, 30 epochs, about 2 h on one H100. ALFFA test, diacritics preserved: **9.48% WER / 3.96% CER**. Pretrained MMS without fine-tuning: 23.7 WER / 9.2 CER. Laleye et al. 2016 Kaldi GMM/HMM: 44.04 WER. Residual errors are "occasional tone mark confusion". On in-the-wild YouTube audio, human quality was only 36.5/100 despite 0.84 mean confidence, so confidence does not reflect tone errors. Whisper defaults to French on Fongbe. Transcripts were NFD/NFC normalised to keep ɖ, ɛ, ɔ and tones. — [arXiv 2606.22274](https://arxiv.org/pdf/2606.22274)
- The same paper notes that the FFSTC (31 h) and FFSTC-2 (61 h) corpora pair Fongbe audio with French translations, and that FFSTC-2 showed tone-marking significantly affects ASR and translation quality. — [arXiv 2606.22274](https://arxiv.org/pdf/2606.22274)
- chrisjay/fonxlsr: wav2vec2-large-xlsr-53 fine-tuned on Fon (8,235 train / 1,107 val / 1,061 test), **test WER 14.97%**, Apache-2.0. — [model card](https://huggingface.co/chrisjay/fonxlsr)
- aioxlabs/dvoice-fongbe: SpeechBrain wav2vec2 + CTC on ALFFA-derived DVoice Fongbe, **test WER 9.00** (v2.0), Apache-2.0. — [model card](https://huggingface.co/aioxlabs/dvoice-fongbe)
- OctaSpace/wav2vec2-bert-fongbe: w2v-bert-2.0 fine-tuned on the "Aloresb" dataset, **WER 24.20%**. No licence field on the card. — [model card](https://huggingface.co/OctaSpace/wav2vec2-bert-fongbe)
- Omnilingual ASR 7B LLM-ASR: Fon CER 1.4 with 137.2 h of training data (Meta's own eval split). — [CSV](https://github.com/facebookresearch/omnilingual-asr/blob/main/per_language_results_table_7B_llm_asr.csv)
- **Yoruba tone**: Olusanya (LoResLM 2026) compared MMS-1B-all, Whisper-small and a Yoruba-specific model on tone-marked vs unmarked text, using WER and Tone Error Rate. Unmarked targets gave substantially lower error. The paper blames tokenization, weak tonal cues in the representations and limited tone modelling in pretraining, and calls for tone-aware tokenization and objectives. — [ACL Anthology 2026.loreslm-1.14](https://aclanthology.org/2026.loreslm-1.14)
- Yoruba dialect benchmark: Whisper emitted no diacritics and had WER above 100. — [arXiv 2406.19564](https://arxiv.org/pdf/2406.19564)
- ÌròyìnSpeech: wav2vec 2.0 fine-tuning plus a trigram LM gave the lowest Yoruba WER. — [arXiv 2307.16071](https://arxiv.org/pdf/2307.16071)
- A 2026 paper argues that WER lumps tone, phonological and lexical errors together for African languages, and that tones (especially mid and downstep) are the hardest. — [arXiv 2602.04716](https://arxiv.org/pdf/2602.04716v1)

### Inferences
- The ALFFA numbers (about 9–15% WER) are word-level on clean read speech, with about 6 h of training. They are not directly comparable to the Zindi syllable-WER, where the baseline is about 21% with w2v-bert-2.0 on 18 h. With about 350 h available, a CTC model starting from a checkpoint that has seen Fon should do much better than the baseline.
- The recurring lesson is that tone errors dominate the residual error. Tone-aware output units (syllable plus tone, or base character plus separate tone-diacritic tokens after NFD), a tone-marked n-gram LM, and keeping the 198 h of uncertain-tone data out of tone supervision, or weighting it down, are the levers. These are inferences, not tested in the cited works.

### Gaps
- I found no published Fon results on 100+ h of data, or with syllable-level WER.
- Not covered for lack of time: Laleye et al. 2016 details, Igbo/Ewe tone-specific ASR studies, and Vietnamese/Mandarin tone-aware CTC literature.

## 3. Which models are strongest for low-resource African ASR in benchmarks

### Takeaway
In the most systematic 2025 benchmark (13 African languages, 1–400 h), **MMS and w2v-BERT 2.0 are the most data-efficient below about 10 h, while XLS-R scales best with more data**. Whisper wins some mid-resource cases, and LM decoding helps most below about 50 h. At about 100–350 h, all three CTC encoders are viable, and the language coverage of pretraining matters most. That favours Omnilingual for Fon.

### Cited Findings
- Nahabwe et al., "Benchmarking ASR Models for African Languages" (Deep Learning Indaba 2025 / PMLR v302), compared Whisper-small, XLS-R-300M, W2v-BERT-2.0 (600M) and MMS-1B on 13 languages, including Ewe and Akan. Example WERs at 1h → 100h:
  - Swahili: XLS-R 58.2 → 23.6, W2v-BERT 32.4 → 24.2, MMS 24.8 → 21.4, Whisper 51.3 → 27.3
  - Akan: XLS-R 100 → 28.0, W2v-BERT 45.6 → 30.3, MMS 98.8 → 31.1
  - Luganda: Whisper 98.9 → 24.9 (best at 100 h)
  - Swahili at 400 h: XLS-R 11.36 vs W2v-BERT 18.50
  - Akan and Ewe plateau after about 50 h with W2v-BERT, with or without an LM.
  - LM decoding: Swahili W2v-BERT at 50 h went 24.45 → 15.98 and Luganda XLS-R at 100 h went 42.87 → 20.68, but out-of-domain LMs hurt (Bambara W2v-BERT 36.8 → 50.2).
  — [arXiv 2512.10968](https://arxiv.org/html/2512.10968v1); [PMLR](https://proceedings.mlr.press/v302/nahabwe26a.html)
- SimbaBench (61 African languages): the SeamlessM4T-v2-based Simba-S was the best ASR model. Its base is NC. — [arXiv 2505.18436](https://arxiv.org/abs/2505.18436); [Simba-H card](https://huggingface.co/UBC-NLP/Simba-H/blob/main/README.md)
- AfriHuBERT gave −2.1% WER on ASR over its mHuBERT-147 baseline (as cited in the Fongbe paper). — [arXiv 2606.22274](https://arxiv.org/pdf/2606.22274)
- Orange SSA-HuBERT base (95M) is competitive with w2v-bert-51 (0.6B) on SSA ASR. It is NC. — [arXiv 2404.02000](https://arxiv.org/pdf/2404.02000)
- DONDO w2v-BERT-2.0 African models average 10–13% WER (Apache-2.0). — [arXiv 2607.21540](https://arxiv.org/abs/2607.21540)

### Inferences
- The finding that small African-specific HuBERTs (95M) can match a 600M w2v-BERT matters for the frugal CPU budget. The commercially usable ones, though, are NC (Orange, mHuBERT), unclear (AfriHuBERT) or not Fon-specific. A practical frugal route is to fine-tune a large commercial teacher (Omnilingual-CTC-300M/1B or w2v-bert-2.0), then distill or prune into a small student (pruned wav2vec2 layers, or FastConformer/Zipformer trained from scratch on teacher pseudo-labels).

### Gaps
- I did not check ML-SUPERB 2.0 leaderboard numbers.
- I did not check the AfriSpeech-200 and NaijaVoices model rankings.

## 4. Prior Zindi African ASR competitions: what won

### Takeaway
Winning Zindi ASR solutions have usually been **fine-tuned XLS-R/wav2vec2 or Whisper**, often **ensembled**, with **n-gram LM decoding** and **noise augmentation**. For an edge or CPU track, a LoRA-fine-tuned Whisper-turbo won one recent Swahili challenge. None of the write-ups I found addresses tone.

### Cited Findings
- **AI4D Tanzania Swahili ASR (winner):** a simple ensemble of an XLS-R inference notebook and an NVIDIA NeMo notebook. The repo also covers XLS-R and Whisper training. — [Zindi discussion](https://zindi.africa/competitions/ai4d-africas-anglophone-research-lab-tanzania-automatic-speech-recognition-challenge/discussions/18923)
- **"Your Voice, Your Device, Your Language" Swahili (2025, top solution):** Whisper-large-v3-turbo variant with LoRA (8-bit loading, fp16, gradient checkpointing). Trained on Sunbird/salt with dynamic noise augmentation (Sunbird/urban-noise-uganda-61k at random amplitude), lr 1e-5, 1 epoch, single T4. Beam 3, repetition penalty 1.2, about 1.24 s/file. **WER 18.22 public / 17.81 private.** — [Zindi blog](https://zindi.world/blog/winning-solution-to-the-swahili-asr-challenge)
- **AI4D Baamtu Wolof (4th):** fine-tuned wav2vec2-XLSR, n-gram LM decoding, and nearest-neighbour snapping to known transcriptions. The author noticed only about 700 unique training transcriptions and built a split without overlapping transcriptions. — [GitHub aismlv/zindi-ai4d-wolof](https://github.com/aismlv/zindi-ai4d-wolof)
- **Google WAXAL ASR Challenge (2026; Lingala, Shona; dataset covers 32 African languages):**
  - 1st, Team Pasketti: an ensemble of 8 models that correct each other's errors.
  - 2nd, Alban Nyantudre: processes each clip several ways and picks the most trusted transcription (test-time augmentation plus selection).
  - 3rd, Abdourahamane Ide Salifou: language-specific context handling.
  - 1,462 participants. Pretrained models had to be openly available.
  — [Google blog](https://blog.google/intl/en-africa/company-news/outreach-and-initiatives/meet-the-winners-of-the-waxal-speech-recognition-challenge/); [Zindi page](https://zindi.africa/competitions/google-waxal-asr-challenge)
- Other relevant past Zindi ASR competitions (pages only, not read): [Intron AfriSpeech-200](https://zindi.africa/competitions/intron-afrispeech-200-automatic-speech-recognition-challenge), [Google ASR Hack Series West Africa](https://zindi.africa/competitions/google-asr-hack-series-west-africa-asr-challenge). There is also a WAXAL-based SSA-HuBERT fine-tune on HF, `yehoshua01/waxal-ssa-hubert-lin`, but its base is NC.

### Inferences
- Big multi-model ensembles (WAXAL-style) don't fit the 1-CPU-thread, RTF ≤ 1, ≤ 1000 MB setting. Use them offline as teachers for pseudo-labelling and distillation instead. Cheap tricks that do carry over: n-gram/KenLM beam search on CTC (if within RTF), noise augmentation, and transcript-overlap-aware validation splits (the Wolof lesson; the Bible single-reader 40 h needs similar care).

### Gaps
- I found no previous Zindi competition on Fon or another tonal Gbe language.
- WAXAL winners' exact architectures and scores were not published in the blog. The Zindi discussion threads were not read.
- Not read: the full write-ups for the AfriSpeech and West Africa challenges.
