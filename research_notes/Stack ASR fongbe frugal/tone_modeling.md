# Tone modeling for frugal Fongbe ASR: inventory of techniques and reported gains

Scope: how to predict lexical tone (diacritics) in CTC-style ASR for tonal languages, with priority on African languages and on what transfers to a small CPU model for Fongbe (metric: syllable-level WER where each syllable token carries its tone; wrong tone = error).

## Output units: combining marks vs precomposed vs tonal syllables vs base+tone tokens

### Takeaway
The strongest number-backed evidence (Mandarin, wav2vec2-CTC) says **tonal syllables as output units beat separate tone units by a wide margin (tone error 2.8% vs 5.5% without LM, 1.7% vs 5.5% with LM)**, because the unit lets a language model help with tone. For Fongbe, the only published comparison (character-level CTC on AfriHuBERT) found that recoding diacritics as base+digit ("o1, o2…") was roughly neutral versus diacritics as characters (22.18% vs 21.98% WER). No study I found directly compares NFD (combining marks) vs NFC (precomposed) for CTC on an African language.

### Cited Findings
- Mandarin, wav2vec2-large (LibriSpeech-960 pretrain) fine-tuned with CTC on Aishell-1 (150 h train): tone error rate (TER) with **tones as units = 5.5%**, **initials + tonal finals = 5.0%**, **tonal syllables = 2.8%** (no LM). — [Yuan et al., Automatic recognition of suprasegmentals in speech (arXiv 2108.01122)](https://ar5iv.labs.arxiv.org/html/2108.01122)
- Same paper: an LM does **not** help when the units are tones (5.54% → 5.56% with a 90M-sentence LM) but **does** help with tonal syllables (2.8% → 2.4% / 2.1% / 1.9% / 1.7% with 120k / 1M / 10M / 90M-sentence LMs). — [arXiv 2108.01122](https://ar5iv.labs.arxiv.org/html/2108.01122)
- Same paper: this wav2vec2 system beat earlier tone recognizers (e.g., Lugosch et al. 2018, 11.7% TER on Aishell-1) **without any F0/pitch features**. — [arXiv 2108.01122](https://ar5iv.labs.arxiv.org/html/2108.01122)
- Mandarin, toned vs toneless pinyin as CTC targets: stripping tones from Pinyin+T output gave a lower toneless error (2.6%) than training directly on Pinyin-T; with a 90M-sentence LM, Pinyin+T 2.5%, Pinyin-T 2.0%, character 5.3%. So training with tones does not hurt the segmental recognition and can help it. — [Decoupling recognition and transcription in Mandarin ASR (arXiv 2108.01129)](https://ar5iv.labs.arxiv.org/html/2108.01129)
- **Fongbe (directly relevant):** AfriHuBERT + 3 dense layers + CTC, SentencePiece *character-level* vocab, 36 h of Fongbe ASR data. Vocab size: 62 with diacritics, 44 with diacritic substitution (e.g., ó→o1, ò→o2, ǒ→o3, ô→o4, applied to monosyllabic words), 36 without diacritics. WER: **with diacritics 21.98%, substitution 22.18%, without diacritics 17.02%** (not directly comparable since there is less lexical confusion). — [Kponou et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/kponou25_interspeech.pdf)
- Same Fongbe paper, cascade ST: ASR with diacritics + NLLB gives BLEU 39.60 vs 37.23 with substitution. The authors conclude that diacritics matter more for translation than for recognition. — [Kponou et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/kponou25_interspeech.pdf); [IWSLT 2025 paper](https://aclanthology.org/2025.iwslt-1.13)
- Yoruba (Common Voice, ~6 h validated, 80/20 split): fine-tuning MMS-1B-all, Whisper-small and AstralZander/Yoruba_ASR on **tone-marked** transcripts was much worse than on non-tone-marked ones. WER 50.27→85.08% (MMS), 37.90→65.70% (Whisper-small), 47.52→76.90% (AstralZander). TER 5.20→52.37% (MMS), 4.20→32.31%, 6.44→30.94%. The author blames tokenisation, weak tonal cues in the representations, and pre-training that does little tone modelling. — [Olusanya, Tone in Yoruba ASR, LoResLM 2026](https://aclanthology.org/2026.loreslm-1.14)
- Vietnamese: ViSpeechFormer decodes each syllable as a factorised vector (initial, rhyme, tone). CER 11.96% / WER 30.49% on ViVOS and CER 5.30% / WER 10.39% on LSVSC, compared against character and subword baselines (search-snippet level; full tables not checked). — [ViSpeechFormer review](https://www.themoonlight.io/review/vispeechformer-a-phonemic-approach-for-vietnamese-automatic-speech-recognition)
- A tone-aware CTC study notes that character outputs let CTC sidestep the alignment problem between tones and phones, but make multilingual or cross-lingual data sharing harder. — [par.nsf.gov 10273578](https://par.nsf.gov/servlets/purl/10273578)

### Inferences
- For a syllable-level tonal metric, the Mandarin evidence favours **tonal-syllable units** (or a tonal-syllable LM over the CTC outputs). A Fongbe syllable inventory with tones (CV/V/N × 4 tone states) is likely a few hundred to about 1–2k units, which a small CTC head can handle on CPU. This needs to be verified on the training transcripts.
- The Yoruba "tone marks hurt" result comes from about 6 h of data and is confounded: the same model has to learn many more output classes, and the TER is measured on different targets. It should not be read as "don't predict tones". It does warn that **under low data, adding tone classes multiplies sparsity**. With 106 h of reliable tones, Fongbe is in a much better regime.
- NFD (base + combining mark as separate CTC tokens) is effectively the "base + tone token" factorisation inside a char-CTC. It shrinks the vocabulary and shares base-letter statistics. The tone token is emitted after the base letter, which CTC handles (a similar idea to the Kponou substitution, which was neutral). NFC multiplies the vocabulary (about 62 vs 36 symbols) without sharing. I found no paper testing NFD vs NFC head-to-head, so the team should A/B test this cheaply.
- Since about 53% of syllables are unmarked, an explicit "unmarked" (mid/default) class is implicitly the majority. In NFD char-CTC, "no combining token" is that class, which may bias toward under-marking. Watch for deletion of rare tones (low 1%).

### Gaps
- No published NFD vs NFC comparison for wav2vec2/HuBERT CTC on Yoruba, Igbo or Fon was found.
- No reported tonal-syllable vs character comparison for any African language.
- Thai and Cantonese unit studies were not retrieved within the search budget.

## Multi-task / factorized models (separate tone head, joint vs separate tiers, hierarchical CTC)

### Takeaway
Results are mixed but consistent in one direction. A **joint (synchronous) phone+tone tier gives a lower joint error**, while **separate (asynchronous) tone tiers give a lower tone error**. Multi-task with extra tiers lowered TER substantially for Vietnamese (48.05 → 33.91). Under about 2 h of data, joint modeling lowered both PER and TER (Na, Chatino).

### Cited Findings
- Autosegmental CTC (multilingual Mandarin/Cantonese/Vietnamese; cross-lingual Lao 1 h), multi-task with equal tier weights. Joint error (JER): synchronous M1 = 55.73 / 45.95 / 53.45 (Mandarin/Cantonese/Vietnamese), asynchronous M3 = 61.07 / 45.91 / 53.37. **TER** with separate tone tiers: M2 = 58.32 / 43.80 / 48.05; 4-tier M4 = **52.09 / 39.02 / 33.91**. Lao cross-lingual: M1 JER 54.36 vs monolingual about 83.81. Conclusion: synchronous is better for joint error, separate tone tiers are better for TER. — [Autosegmental Neural Nets, arXiv 2007.14351](https://ar5iv.arxiv.org/html/2007.14351)
- Na and Chatino (CTC, 10–224 min): joint phone+tone modeling lowered both PER and TER with under 120 min of data. With 120 min or more, results were mixed (joint: lower TER but higher PER in Na, the opposite in Chatino). — [Adams et al. LREC 2018](https://halshs.archives-ouvertes.fr/halshs-01709648v4/file/Adams_et_al2018_LREC.pdf), as summarised in [arXiv 2007.14351](https://ar5iv.arxiv.org/html/2007.14351)
- Mandarin wav2vec2: multitask with TIMIT phonemes improved Hub-4 TER from 6.8% to 4.4–5.2% depending on updates. — [arXiv 2108.01122](https://ar5iv.labs.arxiv.org/html/2108.01122)
- Recent designs with a tone head or auxiliary CTC (numbers not retrieved): SITA for Hmong (tone-classification head + auxiliary CTC + distillation); T-SANDHI for Taiwanese Hokkien (two auxiliary CTC losses, one for citation-form syllables and one for sandhi tones). — [SITA, arXiv 2601.09050](https://arxiv.org/html/2601.09050v1); [T-SANDHI, arXiv 2609.18194](https://arxiv.org/pdf/2609.18194)

### Inferences
- A cheap, frugal design: a shared encoder with (a) a main CTC head over tonal tokens (what the metric scores) and (b) an auxiliary CTC head over **toneless** syllables or characters. The toneless head can also be trained on the 198 h with uncertain tones (see the noisy-labels section). A separate tone-only CTC tier (H/L/R/unmarked) may improve TER further at very little cost (a linear layer).
- The decoding has to merge into tonal syllables for the metric. The synchronous joint tier is the safest for the final output; the separate tiers serve as regularisers.

### Gaps
- No multi-task tone-tier results for any African language with SSL encoders.
- The SITA and T-SANDHI gains could not be extracted.

## Explicit prosodic features (F0/pitch, energy) and what SSL encoders already encode

### Takeaway
SSL encoders, **even those pretrained only on English**, encode lexical tone well above F0 and MFCC baselines in every layer, with a peak in the middle to upper layers. ASR fine-tuning on a tonal language strengthens tone in the later layers. The best wav2vec2 tone recognizers used **no F0**. I found **no paper reporting WER/TER gains from concatenating F0 to wav2vec2/HuBERT features for tonal ASR**. The closest is a HuBERT+F0 fusion for Mandarin mispronunciation detection. Pitch-flattening experiments show that ASR on tonal languages does rely on F0.

### Cited Findings
- wav2vec2 models pretrained on English, French, Mandarin, Vietnamese and Cantonese and probed for Mandarin and Vietnamese tone: **all layers of all models beat the F0 and MFCC baselines**. Tonal-language models do better and improve in higher layers. Non-tonal models drop in the final layer. ASR fine-tuning improves tone probing for the Mandarin model but hurts it for the English model. (Exact numbers appear only in figures.) — [Shen et al., Encoding of lexical tone in SSL models, arXiv 2403.16865](https://arxiv.org/html/2403.16865v2)
- wav2vec2, HuBERT and WavLM layer-wise analysis on Mandarin: wav2vec2 behaves like an autoencoder (early and late layers are acoustic, middle layers abstract). Fine-tuning for ASR improves the later layers for lexically contrastive features such as tone, even when those features are not written in the orthography. — [de la Fuente & Jurafsky, arXiv 2408.13678](https://arxiv.org/pdf/2408.13678)
- Burmese, Thai, Lao and Vietnamese: tone probes peak in the **mid-to-high layers**. ASR fine-tuning aligns the analysed spans with language-specific tone cues. — [How Far Do SSL Speech Models Listen for Tone?, arXiv 2511.12285](https://arxiv.org/html/2511.12285v2)
- North-East Indian tonal languages: tone recognition is best in layers 4–6. — [Gogoi et al. (via search result), arXiv 2506.03606](https://arxiv.org/html/2506.03606v1)
- Pitch flattening (removing F0) degrades ASR much more for tonal languages (Thai, Vietnamese, Mandarin) than non-tonal ones, with systematic tone confusions. — [SIGTYP 2025](https://preview.aclanthology.org/landing_page/2025.sigtyp-1.11.pdf)
- HuBERT + F0 fusion (WORLD-DIO F0, mel-scaled, 256 bins, pitch encoder + fusion block) for Mandarin mispronunciation detection with RNN-T; reported as beneficial for tonal MDD (not plain ASR). — [arXiv 2406.04595](https://arxiv.org/html/2406.04595v1)
- Yoruba tone identification with wav2vec2 features: TER 17.72% vs 19.54% for the best non-wav2vec baseline (search-snippet level; ACM 2024, Ogunremi et al.). — [ACM 10.1145/3690384](https://unpaywall.org/10.1145%2F3690384)
- Yoruba (FLEURS), mHuBERT-147 + 2-block Transformer: **TER 0.372** vs overall feature error 0.151. Mid tone was the hardest (≈0.34). Uneme: TER 0.402, with downstep (the unmarked tone) the hardest. "Tones remain a significant challenge" even when segmental features are recognized. — [Chen, Adeleke & Downey, arXiv 2602.04716](https://arxiv.org/pdf/2602.04716)

### Inferences
- For a small CPU model: if the team distills or fine-tunes a compact SSL encoder, tone information is likely present already, so F0 is optional. For a **from-scratch small conformer on log-mels** (no SSL), adding a 2–3 dimensional pitch stream (Kaldi pitch: NCCF, log-F0, delta) is a classic, almost free addition. This is general HMM-era knowledge for Mandarin and Cantonese; no source was retrieved here to quantify it. CREPE is too heavy for a CPU budget; Kaldi pitch or pYIN is cheap.
- If tone heads or distillation targets use SSL layers, take **middle or upper layers**, not the last layer of a non-fine-tuned model.
- "Unmarked / default" tone classes are the hardest in two African languages (Yoruba mid, Uneme downstep). Fon's unmarked class is 53% of syllables, so expect the confusions to concentrate on unmarked vs high.

### Gaps
- No quantitative F0+SSL fusion result for tonal ASR WER or TER; untested on African languages.
- Exact layer-wise accuracy numbers (figures only).

## Diacritic / tone restoration as text post-processing

### Takeaway
Text-only diacritic restoration for Yoruba reaches about **98% syllable-level and 93% word-level tone accuracy** (older TiMBL work) and a DER of about 5–10% with neural seq2seq or ByT5. Text-only restoration cannot recover tone where the meaning is genuinely ambiguous from text alone. Its value is as an LM or rescoring component combined with acoustic tone posteriors. I found no paper combining restoration with acoustic confidence in a lattice for African languages.

### Cited Findings
- Yoruba tone-mark restoration, TiMBL, syllables as units, 250k-word corpus: mean accuracy **98% syllable-level, 93% word-level** (tone marks only). Older non-neural work reached 76.8% word accuracy on 65.6k words. — [Orife 2018 (related-work summary), arXiv 1804.00832](https://arxiv.org/pdf/1804.00832)
- Attentive seq2seq Yoruba ADR: diacritisation error rate **< 5%** on its evaluation set. — [Orife 2018, arXiv 1804.00832](https://arxiv.org/pdf/1804.00832)
- Orife et al. 2020 built a new modern news test set and improved models (numbers not retrieved). — [Improving Yorùbá Diacritic Restoration, arXiv 2003.10564](https://ar5iv.arxiv.org/html/2003.10564)
- Yo-ByT5 (ByT5-small, byte-level): **DER 10.14%, CER 3.48%**, matching mT5-base with about half the parameters (different, harder benchmark). — [Yo-ByT5, arXiv 2610.01634](https://arxiv.org/pdf/2610.01634)
- Princeton thesis: syllable-based statistical vs seq2seq restoration, both under 20% WER. The syllable method is better at the word level, seq2seq is better per diacritic. — [Princeton thesis](https://theses-dissertations.princeton.edu/entities/publication/e1fe2b1d-9656-4459-8821-da51b8e3a527)

### Inferences
- For Fongbe: a **syllable n-gram over tonal syllables** is effectively a restoration model, frugal and directly composable with CTC beam search (pyctcdecode/KenLM). It is the cheapest way to obtain the "LM helps tone with tonal-syllable units" effect from the Mandarin result.
- A two-stage design (toneless ASR, then text restoration) throws away the acoustic tone evidence. Prefer joint decoding: the acoustic tonal-syllable posteriors plus a tonal LM. A small ByT5 restorer is too heavy for a strict CPU budget, but could be used offline to **relabel** the 198 h uncertain-tone set.
- The 40 h single-speaker Bible text (and any Fon Bible or text corpus) is a good source of tone-marked text for the LM or restorer, if its tone marking is consistent.

### Gaps
- No Fon or Igbo diacritic-restoration accuracy found within the budget. Igbo ADR exists in the literature but was not retrieved.
- No lattice-level fusion of an ADR model with acoustic tone confidence for African ASR.

## Language models with tone-marked tokens

### Takeaway
LMs help tone only when the LM units carry tone *and* lexical context (tonal syllables or words). With tonal syllables, TER fell from 2.8% to 1.7% as the LM grew to 90M sentences. With a tone-only LM there was no gain.

### Cited Findings
- See the numbers above: tonal-syllable units + LM, TER 2.8 → 1.7%; tone units + LM, no change (5.54 → 5.56%). — [arXiv 2108.01122](https://ar5iv.labs.arxiv.org/html/2108.01122)
- The gain grows with LM size: 120k sentences 2.4%, 1M 2.1%, 10M 1.9%, 90M 1.7%. — [arXiv 2108.01122](https://ar5iv.labs.arxiv.org/html/2108.01122)
- Vietnamese: syllable-level output reached a syllable error rate of 6.72%, and adding word segmentation to the labels did not help. — [Vietnamese ASR paper (VNU)](https://jcsce.vnu.edu.vn/index.php/jcsce/article/view/325/136)

### Inferences
- Since the metric is syllable-level, a **syllable n-gram (3–5-gram) over tone-marked syllables** matches the metric exactly. A word n-gram adds longer context but needs a reliable word segmentation. A KenLM binary is CPU-cheap.
- Fon text corpora are small, so most of the gain will come from in-domain transcripts plus the Bible. Expect smaller LM gains than the 90M-sentence Mandarin case. The 120k-sentence point (TER −0.4 abs) is a more realistic target.

### Gaps
- No syllable vs word n-gram tone-error comparison for an African language was found.

## Handling noisy tone labels (198 h uncertain tones)

### Takeaway
No paper addresses noisy *tone* labels specifically. General CTC techniques for noisy or partial labels exist: alternative-token CTC, wild-card or star CTC, token-weighted losses, confidence filtering of pseudo-labels, and gradient masking. These can be adapted by treating the tone as uncertain while keeping the base syllable.

### Cited Findings
- Alternative Temporal Classification (ATC): a generalized CTC that accepts alternative tokens at positions flagged as likely wrong in pseudo-labels. — [arXiv 2308.06547](https://arxiv.org/pdf/2308.06547)
- Gradient masking for pseudo-label training of E2E ASR. — [arXiv 2110.04056](https://ar5iv.labs.arxiv.org/html/2110.04056)
- Lead2Gold: a sequence criterion over candidate transcriptions weighted by a noise model of mistranscription. — [arXiv 1910.07323](https://pdf.arxiv.org/pdf/1910.07323)
- Token-weighted RNN-T down-weights suspicious tokens. The authors state it can be extended to CTC and attention models. — [arXiv 2406.18108](https://arxiv.org/html/2406.18108v1)
- Star Temporal Classification and Wild-card CTC handle partial labels. — [arXiv 2309.15796](https://arxiv.org/abs/2309.15796v1)
- Fongbe corpus practice: recordings with incorrect tone patterns were rejected during validation of the FFSTC extension (61 h total). — [Kponou et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/kponou25_interspeech.pdf)

### Inferences (practical recipes, untested for tone)
1. **Tone-agnostic loss on uncertain data:** train the auxiliary toneless CTC head on all 344 h, and train the tonal head only on the 106 h with reliable tones (plus the Bible if its tones are reliable). This is the simplest and most robust option.
2. **ATC-style "any-tone" arcs:** in the CTC target graph for uncertain utterances, let each vowel accept any tone variant (k2/torchaudio graph CTC). This keeps segmental supervision and lets the model choose the tone.
3. **Confidence relabeling:** train on the reliable 106 h, decode the 198 h with a tonal LM, replace a tone label where the model is confident and disagrees, then retrain (classic self-training with filtering).
4. **Down-weighting:** multiply the loss on uncertain utterances by λ≈0.3–0.5, or smooth labels over tone classes only.

### Gaps
- No published evaluation of tone-specific label noise handling.
- The nature of the "uncertain" annotation (missing vs wrong tones) changes which recipe fits: if marks are missing, option 2 fits better; if marks are wrong, option 3 fits better.

## Fon/Fongbe tone phonology and orthography (what informs the modeling)

### Takeaway
Fon has **two underlying tones (High, Low)**. Surface rising, falling, mid and downstep arise from context: High becomes rising after a voiced consonant; Low is deleted between Highs, leaving a downstep; rising simplifies by context. Writing practice varies: "tones are fully marked in reference books, but not always marked in other writing", and the unmarked state is treated as mid. This means that **a large share of written tone is context-predictable**, which favours models with left/right context (a tonal syllable LM, bidirectional encoders) over local acoustic tone classifiers.

### Cited Findings
- "Fon has two phonemic tones: high and low." High is realized as rising (low-high) after a voiced consonant. In longer phonological words, high tends to persist to the final syllable, and a final phonemic low becomes falling. Low tones disappear between highs but leave a downstep. Rising simplifies to high after a high (no downstep) and to low before a high. In Ouidah, rising and falling are realized as mid. "Tones are fully marked in reference books, but not always marked in other writing." — [Wikipedia: Fon language](https://en.wikipedia.org/wiki/Fon_language)
- Fongbe has four written tones per Kponou et al.: low (grave), high (acute), low-high (caron), mid (macron). **The absence of a tone mark is treated as mid.** They also state that each syllable carries a tone and that missing marks cause confusion. — [Kponou et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/kponou25_interspeech.pdf)
- A Beninese linguistics source describes three level tones (H, L, M) plus a modulated rising tone, with only H and L distinctive (Gbéto). Some authors list up to 11 tonal registers, all realizations of the two basic tones. Gbéto's notation is grave = L, acute = H, horizontal bar = M, plus a specific sign for rising. — [dspace.uac.bj](https://dspace.uac.bj/bitstreams/0a0c959e-aad5-4922-abea-854113e863fb/download); [JWAL article on prosody of loanwords in Fon](https://journalofwestafricanlanguages.org/downloads/send/87-volume3101/427-l-expression-de-la-miminalite-prosodique-dans-les-emprunts-europeens-en-fon)
- Note on a conflict: the Wikipedia orthography section, as extracted by the fetch tool, described the diacritic mapping inconsistently (for example, "acute marks rising"). That is probably an extraction artefact. The challenge's convention (acute = high, grave = low, caron = rising, unmarked) matches Kponou et al. and Gbéto. — [Wikipedia: Fon language](https://en.wikipedia.org/wiki/Fon_language)
- Prior Fongbe ASR: ALFFA (about 6 h), first continuous system 44.04% WER with diacritics (Laleye et al. 2016, as quoted on a model card). A community MMS-300m model self-reports 9.48% WER and 3.96% CER on the ALFFA test set (not peer-reviewed). OkwuGbe is an end-to-end Fon/Igbo ASR system. — [HAL 01436788](https://hal.archives-ouvertes.fr/hal-01436788); [HF model card](https://huggingface-proxy-6ci.pages.dev/Professor/mms-300m-fongbe); [OkwuGbe, arXiv 2103.07762](https://arxiv.org/pdf/2103.07762)
- The Saxwe-Gbe study (Leiden) describes a three-way underlying tonal contrast. That is a related language, not Fon. — [Leiden thesis](https://scholarlypublications.universiteitleiden.nl/access/item%3A2912559/view)

### Inferences
- Training-data statistics (53% unmarked, 37% high, 9% rising, 1% low) fit the phonology. Rising is largely a surface High after a voiced consonant, so **rising vs high is partly predictable from the preceding consonant**. Tonal-syllable units (which include the onset) capture this for free; NFD char-CTC must learn it.
- Low (grave) is very rare (1%). Expect poor recall; consider class-balanced weighting on the tone tier, or accept the small impact on the metric.
- Because marking is inconsistent in general writing, part of the "uncertain" 198 h may have *missing* marks rather than wrong ones. If so, unmarked-vs-marked confusions are the main noise. That supports the "any-tone" arcs or masking the tone loss on that subset.
- Downstep and tone spreading across words mean tone context goes beyond the syllable. A syllable 3–5-gram LM and a bidirectional encoder are appropriate.

### Gaps
- The official CNLA (2008) Beninese national alphabet rules on which tones are written (for example, whether mid or high is left unmarked by convention) were not retrieved.
- No formal Fon tone-sandhi analysis with corpus frequencies was found within the search budget.
- Whether the Bible orthography marks tones consistently with the challenge data is unknown and should be checked empirically.
