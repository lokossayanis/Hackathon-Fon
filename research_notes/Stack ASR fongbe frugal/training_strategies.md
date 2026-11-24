# Training strategies for a frugal Fongbe ASR (KD, pseudo-labels and noisy data, small-GPU fine-tuning)

Scope: recipes and expected gains for the Zindi "Frugal Tonal ASR for Fongbe" pipeline. The data is 106 h of reliable transcripts, 198 h with uncertain tone marks and 40 h from a single Bible reader. The teacher is w2v-BERT 2.0 (600M) with CTC. The student must run on 1 CPU thread at RTF <= 1, in <= 1000 MB on disk and <= 2 GB RAM.
Evidence base: about 20 searches and fetches (2026-11-22). Numbers marked **[estimate]** are mine, not from a source.

## 1. Knowledge distillation (CTC logit KD, sequence-level KD, SSL distillation, distil-whisper, compressing the teacher)

### Takeaway
Distilling a large SSL CTC teacher into a ~40M Conformer CTC student helps a little. On TED-LIUM (207 h) it closed about 25-40% of the teacher-student gap: teacher 4.8, student 6.4, KD student 6.0 WER. The student still stays clearly behind the teacher. For our setting, sequence-level KD (teacher transcripts on extra audio) works mainly as a data-cleaning and data-augmentation tool. Frame-level logit KD is a cheap extra loss term.

### Cited Findings
- **CTC frame-level logit KD, matched setting (RWTH, 2025).** The teacher was HuBERT Large (~317M) with a linear CTC head. The student was a 12-layer Conformer (d=384, ~42M params). Results are WER with a 4-gram LM. On TED-LIUMv2 dev/test: teacher 4.8/5.4, student without KD 6.4/7.0, student with logit KD 6.0/6.7. On LibriSpeech dev-other/test-other: teacher 4.0/4.0, baseline 6.0/6.6, KD 5.6/6.1. The best KD scale depended on the corpus (0.9 for TED, 0.25 for LBS). — [Hannan et al., arXiv 2506.01503](https://arxiv.org/html/2506.01503v1)
- In the same paper, the best result (TED 5.6/6.3) came from "symmetric blank selection" with the CTC loss removed altogether. That makes the KD label-free, so it can run on untranscribed audio. Blank elimination helped on TED (dev 5.8) but hurt on LBS (dev-other 6.9). — [arXiv 2506.01503](https://arxiv.org/html/2506.01503v1)
- The same authors did not train students on teacher pseudo-labels, saying this "has been shown not to be helpful when doing distillation" (they cite Zeineldeen et al.). — [arXiv 2506.01503](https://arxiv.org/html/2506.01503v1)
- **Sequence-level KD / distil-whisper.** Distil-Whisper is 5.8x faster with 51% fewer parameters, and stays within 1% WER of the teacher out of distribution. It was trained on large-scale pseudo-labels filtered by a WER heuristic. — [Gandhi et al., arXiv 2311.00430](https://arxiv.org/abs/2311.00430)
- Distil-Whisper's WER-threshold ablation: the average validation WER went from 13.4 with no filtering to 11.4 with a 10% (or 5%) threshold between the pseudo-label and the ground truth. The 10% threshold discarded 45.4% of the data and the 5% threshold discarded 60.3%. A threshold of 10% was chosen. — [arXiv 2311.00430](https://arxiv.org/pdf/2311.00430)
- uDistil-Whisper replaces the ground-truth WER filter with label-free proxies, such as WER against a second "proxy" ASR model. Its best distilled models reportedly beat the teacher by 5-7 WER points in low-data regimes. — [Waheed et al., arXiv 2407.01257](https://arxiv.org/abs/2407.01257v5)
- Sequence-level distillation gave the largest relative WER reduction (20%) over the strongest baseline in low-resource video ASR. That result is for an encoder-decoder model, not CTC. — [arXiv 2005.07850](https://ar5iv.arxiv.org/html/2005.07850)
- **Distilling SSL models.** DistilHuBERT cuts HuBERT's size by 75% and runs 73% faster. On SUPERB it has 23.49M params and 13.37% ASR WER without an LM, against roughly 6.4% for HuBERT Base. Those 23.5M params exclude the 94.7M teacher needed to produce it. — [DistilHuBERT, arXiv 2110.01900](https://ar5iv.labs.arxiv.org/html/2110.01900); [FitHuBERT 2207.00555](https://arxiv.org/pdf/2207.00555)
- DPHuBERT (joint distillation and structured pruning) compresses HuBERT Base (95M) to 24M in about 18 + 6 GPU hours. It beats DistilHuBERT, FitHuBERT and FitW2V2 on 8 of 10 SUPERB tasks. With only 100 h of data it matches 960 h distilled models on several tasks. A WavLM Base+ variant (DPWavLM, ~23.6M) is better still. — [Peng et al., arXiv 2305.17651](https://arxiv.org/abs/2305.17651); [GitHub](https://github.com/pyf98/DPHuBERT)
- Other teacher-student compression of wav2vec 2.0: one student was 4.8x smaller and 2x faster at a 7% relative WER cost. — [Shrinking Bigfoot, arXiv 2103.15760](https://ar5iv.labs.arxiv.org/html/2103.15760). DistillW2V2 (streaming, LF-MMI KD loss) reported 9-23.4% relative WER degradation. — [arXiv 2303.09278](https://ar5iv.labs.arxiv.org/html/2303.09278)
- **Layer dropping or pruning as an alternative.** In a Whisper encoder study, removing the top 1-2 encoder layers caused only marginal WER degradation (2-4%), and LoRA recovered much of that loss. — [arXiv 2602.10350](https://arxiv.org/html/2602.10350v1). PARP prunes XLS-R/wav2vec2 weights in an unstructured way during fine-tuning. — [arXiv 2106.05933](https://arxiv.org/pdf/2106.05933). In an XLS-R phoneme model, removing the top 2 layers even improved PER, without re-fine-tuning. — [arXiv 2603.27981](https://arxiv.org/html/2603.27981)

### Inferences
- **The teacher cannot be shipped as is**, judging by size: 600M params in fp32 is about 2.4 GB. Even int8 (~600 MB) would almost certainly break RTF <= 1 on a single CPU thread **[estimate]**. A compressed w2v-BERT only becomes plausible by cutting it to about 6-8 of its 24 layers (~150-200M) and quantizing to int8. That would still be borderline on RTF **[estimate; benchmark first]**. A separate 20-45M student (Zipformer, Conformer-CTC or a DPHuBERT-style model) is the safer path.
- **Recommended KD recipe [synthesis].**
  1. Fine-tune the w2v-BERT teacher on the clean 106 h plus the 40 h Bible data, then on the filtered 198 h.
  2. Run the teacher once over all audio and store top-k (k ~ 8-16) frame posteriors to disk. Teacher and student frame rates must match (w2v-BERT is 20 ms; the w2v-BERT adapter subsamples further, so check this). Zipformer-CTC outputs at about 40 ms, so you would need to pool teacher frames or train the student at the same rate.
  3. Train the student with `L = CTC(gt or filtered labels) + λ·KL(teacher || student)`, with λ around 0.25-1.0 (tune it; the best value was corpus-dependent).
- **Realistic expected gain [estimate].** Logit KD gives a 5-10% relative WER reduction over the same student trained without KD (TED: 6.4 to 6.0). A student 15-40% relative worse than the teacher is typical at this size.
- Sequence-level KD (teacher transcripts) matters most for the 198 h subset with uncertain tones. Replacing or filtering its labels with teacher output is where the larger gain probably lies (see section 3).

### Gaps
- I found no published CTC KD result specifically from w2v-BERT 2.0 to a small student, and none on a tonal or African language.
- I found no published RTF or CPU-latency numbers for layer-truncated w2v-BERT 2.0.
- I did not retrieve per-task SUPERB WER numbers for DPHuBERT.

## 2. Training small models from scratch (~300 h) vs fine-tuned SSL

### Takeaway
On low-resource African languages, fine-tuned SSL models clearly beat from-scratch Conformers. At around 100-300 h a from-scratch Zipformer or Conformer becomes viable, but it still trails SSL models. The best frugal design is a small model trained with teacher KD and teacher-cleaned labels, not one trained purely from scratch.

### Cited Findings
- **Yoruba (IroyinSpeech, about 15k utterances):** a from-scratch 12-layer Conformer + RNN LM reached 69.7% WER against 40.6% for fine-tuned XLSR-300M. — [arXiv 2307.16071](https://arxiv.org/pdf/2307.16071)
- **African ASR benchmark (13 languages, 1-400 h):** MMS and w2v-BERT are the most data-efficient models at very low resource levels, XLS-R scales better with more data, and Whisper does well in mid-resource settings. — [Nahabwe et al., arXiv 2512.10968](https://arxiv.org/html/2512.10968v1)
- **w2v-BERT 2.0 WER (no LM) at 50 h and 100 h** — [arXiv 2512.10968](https://arxiv.org/html/2512.10968v1):

  | Language | 50 h | 100 h | Other |
  |---|---|---|---|
  | Ewe (tonal, related to Fon) | 34.1 | 32.2 | |
  | Akan (tonal) | 30.0 | 30.3 | |
  | Lingala | 24.65 | 24.19 | |
  | Luganda | 44.26 | 41.77 | 200 h: 39.75 |
  | Swahili | 24.45 | 24.21 | 200 h: 18.86; 400 h: 18.50 |

  Gains flatten beyond about 50-100 h, apart from a jump for Swahili at 200 h.
- Same benchmark, effect of a 5-gram KenLM: Luganda 41.77 to 18.96 at 100 h, Swahili 18.50 to 11.79 at 400 h, Shona 23.54 to 8.61 at 50 h. The LM hurt where the text domain was mismatched (Bambara 36.8 to 50.2; Bemba at 50 h). — [arXiv 2512.10968](https://arxiv.org/html/2512.10968v1)
- **Existing Fongbe results.** Results on the ALFFA Fongbe data (about 10 h) are not comparable to the challenge data:
  - Kaldi triphone + LDA/MLLT: 22.25% WER. — [ALFFA README](https://github.com/besacier/ALFFA_PUBLIC/blob/master/ASR/FONGBE/README.md)
  - XLSR-53 fine-tune: 14.97% WER. — [chrisjay/fonxlsr](https://huggingface.co/chrisjay/fonxlsr/raw/main/README.md)
  - DVoice wav2vec2: 9.00% WER / 3.98% CER, though the model card is internally inconsistent. — [aioxlabs/dvoice-fongbe](https://huggingface.co/aioxlabs/dvoice-fongbe/blob/main/README.md?code=true)
  - A 2026 arXiv paper reports MMS-300M at 9.48% WER (unverified provenance). — [arXiv 2606.22274](https://arxiv.org/pdf/2606.22274)
  - w2v-BERT 2.0 fine-tuned on AlorésB Fongbe: 24.20% WER (lr 3e-5, batch 3, 3 epochs). — [OctaSpace/wav2vec2-bert-fongbe](https://huggingface.co/OctaSpace/wav2vec2-bert-fongbe)
- **Zipformer reference points:** Zipformer-small has 23.2M params and reaches 2.42/5.73 WER on LibriSpeech test-clean/other (960 h, 50 epochs, 2x V100-32GB). Zipformer converges faster and uses less memory than earlier encoders. — [icefall README](https://github.com/k2-fsa/icefall); [Zipformer, arXiv 2310.11230](https://arxiv.org/html/2310.11230v4). A Zipformer-small CTC variant is about 25M params. — [pkufool/zipformer-small](https://huggingface.co/pkufool/zipformer-small)
- One study trained Zipformer transducers from scratch on per-language CommonVoice with the default icefall recipe, for 30 epochs on one RTX 3090. — [arXiv 2409.13514](https://arxiv.org/pdf/2409.13514)
- CR-CTC (consistency regularisation on CTC) is a recent icefall-era technique that makes CTC-only Zipformers competitive with transducers. — [arXiv 2410.05101](https://arxiv.org/html/2410.05101v4)

### Inferences
- **Expected WER for a from-scratch Zipformer-CTC trained on about 300 h of Fongbe with uncertain tone labels [estimate]:**
  - Likely 1.3-2x the w2v-BERT teacher's WER without KD.
  - The gap should narrow with teacher-cleaned labels plus logit KD.
  - Unseen-speaker generalisation is the main weakness of from-scratch models with only a few hundred speakers.
- **Training time on a single consumer GPU [estimate]:**
  - A ~25M Zipformer on about 300 h of audio for 30 epochs means roughly 9,000 h of audio processed.
  - On a T4 with fp16, expect very roughly 2-4 min per hour of audio processed. That totals about 15-30 GPU-hours, which fits within one or two Kaggle weeks.
  - On a 6 GB RTX 3050/4050, use max-duration around 200-300 s per batch. Expect it to be about 1.5-2x slower than a T4.
  - Verify all of this with a 1-epoch timing run.
- Precompute fbank features with lhotse; icefall's standard pipeline does this. Copying lhotse manifests and shards to Kaggle datasets avoids re-extracting features in each session.
- A Fongbe text corpus (Bible text plus training transcripts) can feed an n-gram LM. Given the KenLM results above, it is likely the cheapest large gain, if the challenge rules allow an LM within the RAM limit. That needs to be confirmed against the rules.

### Gaps
- I found no clean head-to-head (from-scratch Zipformer vs SSL) at 100-300 h for any African or tonal language.
- I found no published wall-clock training times for icefall recipes on a T4 or RTX 3050/4050.
- I found no Fongbe result on the challenge's own data.

## 3. Noisy labels: confidence filtering, CTC-loss filtering, source weighting, iterative pseudo-labelling and the noisy-diacritic subset

### Takeaway
Filtering noisy targets against a strong model's output is the best-evidenced lever: distil-whisper gained 2 WER points by discarding 45% of its data. Noisy student training with filtering and augmentation is the most-cited semi-supervised recipe. Robust CTC variants (OTC/BTC) are an alternative when the label noise is structured, as it is with tone marks.

### Cited Findings
- **WER-threshold filtering against a teacher's transcripts:** a 10% threshold reduced validation WER from 13.4 to 11.4 while dropping 45.4% of the data. A threshold that is too loose keeps hallucinations; one that is too strict keeps only easy samples. — [Distil-Whisper, arXiv 2311.00430](https://arxiv.org/pdf/2311.00430)
- **Label-free filtering:** use pWER (agreement between the teacher and a proxy model) instead of the ground truth. — [uDistil-Whisper, arXiv 2407.01257](https://arxiv.org/abs/2407.01257v5)
- **Improved Noisy Student Training (Park et al.):**
  - Labelled data: LibriSpeech clean 100 h; unlabelled: the other 860 h.
  - The baseline of 5.5/16.9 WER (test-clean/test-other) improved to 1.7/3.4 after iterative NST with gradational filtering, SpecAugment and adaptive augmentation.
  - Gradational self-training was not effective without filtering and augmentation.
  - [arXiv 2005.09629](https://arxiv.org/pdf/2005.09629)
- **Self-training with confidence filtering (Kahn et al.):** length-normalised seq2seq log-likelihood was used as the confidence score. With 4-model ensembles and filtering, the noisy setting gained 33.9% relative WER over a 100 h baseline. — [arXiv 1909.09116](https://ar5iv.arxiv.org/html/1909.09116)
- Confidence filtering "will not always work perfectly since most pseudo-label sequences would contain errors". The gradient-mask method trains on pseudo-labels more robustly. — [arXiv 2110.04056](https://ar5iv.labs.arxiv.org/html/2110.04056)
- **Robust CTC losses for erroneous transcripts:** with more than 50% synthetic errors on LibriSpeech, Omni-temporal Classification (OTC) still reached 10-30% WER while plain CTC failed completely. BTC and generalised CTC accept alternative tokens at suspect positions. — [arXiv 2309.15796](https://arxiv.org/pdf/2309.15796); [arXiv 2308.06547](https://arxiv.org/pdf/2308.06547)
- Strongly filtering divergent subtitle segments helped in a naive training setup. — [arXiv 2502.03212](https://arxiv.org/pdf/2502.03212)
- Filtering on an automatic transcript-quality metric reduced WER both on artificially corrupted data and on real fieldwork corpora. — [par.nsf.gov 10632291](https://par.nsf.gov/servlets/purl/10632291)

### Inferences (recipe for the 198 h with uncertain tones) [synthesis]
1. **Train teacher T0 on the clean data only** (106 h + 40 h Bible).
2. **Score each noisy utterance three ways:**
   - (a) CER/WER between T0's greedy output and the provided label, computed with tones (as the metric does).
   - (b) The same computed with tones stripped.
   - (c) The CTC loss per frame of the provided label under T0.

   A low stripped error with a high toned error means the base letters are right and the tone marks are suspect.
3. **Bucket and act:**
   - **Agree** (toned CER below about 5-10%): keep the original label.
   - **Base letters agree, tones disagree:** replace the label with T0's toned output (sequence-level pseudo-label). This counts as automatic relabelling, which the rules allow, not manual correction. Alternatively, keep the label at a down-weighted loss (e.g. 0.3-0.5).
   - **Base letters disagree** (stripped CER above about 20-30%): drop the utterance, or keep it only for label-free logit KD with no CTC term.
4. **Retrain as T1 on everything, then iterate** (NST, 1-2 rounds; the time budget allows no more). Use SpecAugment and speed perturbation on the student (the "noise" in noisy student).
5. **Weight data by source:** with samplers such as lhotse's CutSet.mux, use weights like clean 1.0, filtered-noisy 0.5-1.0 and Bible to match its test share. Do not let 40 h from one speaker dominate the general-speaker model.

Expected gain **[estimate]**: a 5-15% relative WER improvement over naively mixing all 304 h. The size depends on how wrong the tone marks really are. Plain CTC is fairly robust to light label noise, so measure the effect on a clean dev set before investing in OTC/BTC.

### Gaps
- I found no paper on noise specific to tone or diacritic marks. Every method above concerns word-level or token-level noise.
- I found no paper that uses per-utterance CTC loss itself as the filter (the "small-loss trick" for ASR). It is standard practice, but I found no citable numbers for it.

## 4. Fine-tuning w2v-BERT 2.0 / XLS-R on a 6 GB GPU and on a T4

### Takeaway
The official HF recipe trains on a 16 GB GPU in fp16 with gradient checkpointing and an effective batch of 32. A T4 handles it: it supports fp16 but not bf16. On 6 GB, full fine-tuning of the 580M model needs 8-bit Adam, gradient checkpointing, a frozen lower stack and a small max-duration, or LoRA. The literature shows LoRA costs WER for XLS-R, so the 6 GB laptops are better used for the student.

### Cited Findings
- **HF "Fine-tune w2v-BERT 2.0" (Mongolian Common Voice 16, ~14 h):**
  - Optimisation: lr 5e-5, per-device batch 16, gradient accumulation 2, 10 epochs, warmup 500 steps.
  - Memory and precision: fp16, gradient checkpointing, group_by_length.
  - Regularisation off: all dropouts at 0.0, mask_time_prob 0.0, layerdrop 0.0.
  - CTC and head: ctc_loss_reduction "mean", add_adapter=True. The model has 580M params and a 37-token vocabulary.
  - Result: final WER 32.4%, against 33.3% for Whisper-large-v3, with w2v-BERT 10-30x faster.
  - Guidance: warmup ratio 5-15%, Adam β2 of 0.95-0.98, and 10-35 ms of audio per CTC token.
  - The benchmark GPU was a 16 GB V100 (Colab) with batch sizes of 1-8.
  - [HF blog](https://huggingface.co/blog/fine-tune-w2v2-bert)
- **African benchmark setup for w2v-BERT:**
  - Precision and memory: bf16 with activation checkpointing; frozen feature extractor plus a linear head.
  - Optimiser: AdamW with gradient clipping, lr tuned within 1e-5 to 1e-3 on a linear schedule with 10% warmup, effective batch 64.
  - Regularisation: dropout 0.1; early stopping with patience of 10 epochs.
  - Hardware: 24-80 GB GPUs.
  - w2v-BERT needed more training time than XLS-R.
  - [arXiv 2512.10968](https://arxiv.org/html/2512.10968v1)
- **Throughput reference from the brief:** the official starter notebook trained w2v-BERT 2.0 on 18 h in 2 h 32 on a T4. Epochs and batch size were not stated, so I cannot derive hours of audio per GPU-hour. If it was one epoch, that is about 7 h of audio per GPU-hour **[estimate, verify]**.
- **LoRA vs full fine-tuning for XLS-R:**
  - Arabic CV: full fine-tuning 23.03% WER, LoRA 36.10% (about 2% of params trained), DoRA 45.20%. — [ACL Anthology 2026.abjadnlp-1.40](https://aclanthology.org/2026.abjadnlp-1.40.pdf)
  - Cape Verdean Creole: full fine-tuning was best (WER 0.212). — [RAIL 2026](https://aclanthology.org/2026.rail-1.7/)
  - Whisper on Frisian: LoRA matched full fine-tuning with 1.4% of params. — [thesis](https://campus-fryslan.studenttheses.ub.rug.nl/539/1/MA-5521904-X-Liu.pdf)
  - Adapters with 20x fewer trainable params matched full fine-tuning on Sinhala. — [review, arXiv 2610.05681](https://arxiv.org/pdf/2610.05681)

### Inferences [estimates; verify with `torch.cuda.max_memory_allocated`]
- **Memory arithmetic for 580M params in fp16 mixed precision:**
  - Optimizer and weights: fp32 master weights (2.3 GB) + fp32 gradients (2.3 GB) + AdamW states (4.6 GB) is about 9.3 GB before activations.
  - On a T4: this fits in 16 GB with gradient checkpointing and batches of about 100-200 s of audio.
  - On 6 GB, full fine-tuning is infeasible with standard AdamW. bitsandbytes 8-bit AdamW shrinks the optimiser states from 4.6 GB to about 1.2 GB (8-bit optimisers save about 75% of state memory, per Dettmers et al. 2021). That is still about 6 GB of states plus weights plus gradients, so you also have to freeze the bottom 12+ layers, or use LoRA (r=16-32 on q/k/v/o and FFN), or both.
- **Practical split:** run teacher fine-tuning on Kaggle T4s. Do not try bf16 on a T4 (it emulates bf16 slowly or errors); use fp16 with a GradScaler. Run teacher inference (posterior dumps) and Zipformer student training on Kaggle as well. Use the laptops for student experiments, feature extraction and CPU RTF benchmarking.
- **T4 recipe for the teacher [synthesis of HF blog and benchmark]:**
  - Optimisation: lr 3e-5 to 5e-5 (up to 1e-4 if under-fitting at ~300 h), warmup 10%, β2 0.98, effective batch about 32 utterances or about 400-800 s of audio, about 10-20 epochs on clean data.
  - Memory: fp16, gradient checkpointing.
  - Regularisation: unlike the 14 h blog setup, enable a little regularisation at 300 h (mask_time_prob about 0.05, layerdrop about 0.05-0.1, dropout 0.1).
  - Freeze the feature projection for the first steps.
- **Kaggle session limits (12 h per session; about 30 GPU-hours per week per account, per the brief):** save checkpoints, optimizer state, sampler state and the random number generator (RNG) state every 30-60 minutes. Resume across sessions and accounts using Kaggle Datasets as a checkpoint store.

### Gaps
- I found no published memory or throughput benchmark for w2v-BERT 2.0 on a T4 or a 6 GB GPU.
- I did not open the bitsandbytes or PEFT docs. The 75% figure is the commonly cited claim from the 8-bit optimiser paper (arXiv 2110.02861), and I have not re-verified it in this session.
- I found no LoRA results for w2v-BERT 2.0 specifically.

## 5. Speed tricks: feature precomputation, length sorting, SpecAugment, speed perturbation, learning rates

### Takeaway
Group or sort by length and batch by total duration. Precompute features once. Use SpecAugment and 3-way speed perturbation for the from-scratch student (standard in icefall). For w2v-BERT, the HF blog's lr of 5e-5 with fp16 and checkpointing is the documented starting point.

### Cited Findings
- HF uses group_by_length=True with gradient checkpointing and fp16; lr 5e-5, warmup 500, β2 of 0.95-0.98 suggested. Masking and dropout were off for 14 h of data. — [HF blog](https://huggingface.co/blog/fine-tune-w2v2-bert)
- In NST, SpecAugment and adaptive augmentation were essential. Self-training without augmentation or filtering was ineffective. — [arXiv 2005.09629](https://arxiv.org/pdf/2005.09629)
- icefall recipes build on lhotse manifests with precomputed features. — [icefall GitHub](https://github.com/k2-fsa/icefall)

### Inferences
- w2v-BERT 2.0 takes 80-dim fbank input via SeamlessM4TFeatureExtractor. Precompute these features once and store them as fp16 arrays, about 0.6 MB per minute **[estimate]**, so the dataloader becomes I/O-bound rather than CPU-bound. This matters on Kaggle, which has only 4 CPU cores.
- Add speed perturbation (0.9/1.0/1.1) to the student, not to the teacher. For the teacher it triples the cost for a small gain at 300 h **[estimate]**.
- Cap utterance length (e.g. 20-30 s) to avoid out-of-memory errors (OOM), and use duration-bucketed samplers (lhotse DynamicBucketingSampler) rather than fixed batch sizes.

### Gaps
- I found no quantified ablation of speed perturbation for w2v-BERT fine-tuning.

## 6. Speaker and domain adaptation for the single Bible reader

### Takeaway
I found no source specific to this. The standard approach (synthesis) is to include the 40 h single-speaker set in training at a controlled weight. Because the test reader is the same speaker, in-speaker accuracy is likely already high. The main risk is the read-speech style and vocabulary bleeding into the general-speaker model.

### Cited Findings
- Bible recordings are a common source of low-resource ASR data (Snow Mountain, MMS). — [Snow Mountain, arXiv 2206.01205](https://arxiv.org/pdf/2206.01205)
- With a domain-matched text corpus, a domain LM gives large WER gains, and a mismatched one hurts. — [arXiv 2512.10968](https://arxiv.org/html/2512.10968v1)

### Inferences [synthesis]
- **Option A, one model:** mix in the Bible data at about its share of the test set. Validate separately on held-out Bible books (a speaker-matched dev split) and on held-out speakers from the general set.
- **Option B, small fine-tuned branch:** after general training, fine-tune only the top layers or the CTC head on the Bible data, then route test utterances with a speaker or domain classifier. This doubles the model size, so it is only viable if two students fit in 1000 MB.
- **Bible-text LM:** the full Fongbe Bible text, minus the test books, could bias decoding for the Bible test portion, if rules and RAM allow an LM.
- **Stratified dev split:** hold out entire speakers for the general set and entire books for the Bible set. Otherwise dev WER will be optimistic, because the test has unseen speakers.

### Gaps
- I found no paper quantifying single-speaker adaptation gains for SSL CTC models on read Bible speech.

## 7. Reproducibility (scores are recomputed for winners)

### Takeaway
CTC on CUDA is non-deterministic by default. Setting cudnn.deterministic, fixing seeds and recording the sampler order gives near-reproducibility. Bit-exact reproducibility across GPU types (T4 vs RTX 40xx) is not achievable, so the deliverable should be the trained checkpoint and an inference script that is deterministic on CPU.

### Cited Findings
- PyTorch documents that ctc_loss can pick a nondeterministic cuDNN algorithm in the forward pass and produce nondeterministic gradients in the backward pass on CUDA. Setting `torch.backends.cudnn.deterministic = True` makes it deterministic, at some performance cost. — [PyTorch ctc_loss docs](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.ctc_loss.html)

### Inferences [synthesis]
- **Seeds and determinism:** fix `random`, `numpy`, `torch` and `cuda` seeds (HF `set_seed`, `TrainingArguments(seed=..., data_seed=...)`). Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `torch.use_deterministic_algorithms(True, warn_only=True)` so that the remaining nondeterministic ops are logged.
- **Log the data pipeline:** record dataset hashes, manifest versions, filter thresholds, the teacher checkpoint hash used for pseudo-labels, and library versions (pip freeze). Pseudo-labelling makes the pipeline multi-stage, so every stage needs its own artefact on Kaggle Datasets.
- **CPU inference:** greedy CTC decoding on CPU with 1 thread is deterministic. Export the final student to ONNX or int8 and record its exact quantisation calibration set.

### Gaps
- I did not verify whether `use_deterministic_algorithms(True)` raises an error on the CTC backward pass in current PyTorch versions. Test it on the target version.

---

### Pipeline sketch for the 2-3 week timeline [synthesis; all timings are estimates]

| When | What | Where |
|---|---|---|
| Days 1-3 | Teacher T0: w2v-BERT 2.0 trained on clean 106 h + Bible 40 h (fp16, gradient checkpointing, lr 5e-5) | T4 (about 2 accounts) |
| Same days | Student baseline: Zipformer-CTC (~20-30M), from scratch on clean data | 4050/3050 or a T4 |
| Days 4-5 | Score the 198 h with T0 (toned and stripped CER, CTC loss), bucket it, relabel tones automatically | T4 |
| Days 6-9 | Teacher T1 on clean + filtered/relabelled data; dump top-k posteriors for all audio | T4 |
| Days 8-14 | Student trained with CTC on the T1-cleaned labels + logit KD (λ swept over 0.25/0.5/1.0), SpecAugment, speed perturbation; optional second NST round | T4 + laptops |
| Final days | int8 export, 1-thread RTF/RAM check, optional n-gram LM if allowed, reproducibility package | Laptops |
