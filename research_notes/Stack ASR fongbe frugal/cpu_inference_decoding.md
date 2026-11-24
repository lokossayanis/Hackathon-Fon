# Single-thread CPU inference and n-gram LM decoding for the Fongbe frugal ASR stack

Budget framing (derived from the challenge constraints, not from a source): 21.8 h of test audio = 78,480 s. RTF ≤ 1 over the whole test gives a total wall-clock budget of about 21.8 h on one thread, including model loading, feature extraction, the acoustic model and decoding. Loading (seconds) is negligible against that. The binding constraints are therefore (a) acoustic-model compute per audio second, (b) the 1000 MB weight cap, which rules out fp32 for 600M-param models, and (c) the 2 GB peak RAM, which rules out full-attention passes over 100 s utterances at 50 Hz (see Q3). A safety margin is essential: the organisers' "recent x86-64" CPU may lack AVX-512/VNNI.

## Q1. Single-thread CPU RTF and compute per audio second, by architecture and runtime

### Takeaway
Few sources report clean single-thread x86 numbers. The best measured anchor is Parakeet-TDT-0.6B int8 in sherpa-onnx at RTF 0.22 on one ARM Cortex-A76 core (7.4 s clip). FLOP estimates say w2v-BERT 2.0 (50 Hz, 24 Conformer layers, d=1024) costs about 4x more per audio second than a 0.6B FastConformer (12.5 Hz). It probably fits RTF ≤ 1 on one modern x86 thread in int8, but with a much thinner margin. XLS-R 300M sits in between. Zipformer and small FastConformers are an order of magnitude cheaper.

### Cited Findings
- sherpa-onnx, parakeet-tdt-0.6b-v2 int8 (encoder 622 MB int8, decoder 6.9 MB, joiner 1.7 MB) on RK3588, pinned to Cortex-A76 cores. RTF 0.220 with 1 thread (1.639 s for a 7.435 s clip), 0.142 with 2, 0.118 with 3, 0.088 with 4 threads — [sherpa-onnx NeMo transducer models](https://csukuangfj.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)
- Same page, 2 threads, unnamed CPU. parakeet-tdt-0.6b-v3 int8 RTF 0.325 on a 3.8 s clip, but 0.028 on 334 s of audio with VAD segmentation. parakeet-tdt-0.6b-v2 int8 RTF 0.118 on 7.4 s. Short clips inflate RTF because of fixed overhead. GigaAM-v2 (Conformer, 226 MB int8 encoder) RTF 0.382 with 2 threads on 11.3 s — [sherpa-onnx NeMo transducer models](https://csukuangfj.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)
- Community int8 ONNX Parakeet-TDT-0.6B-v3 reported at about 29.7x real-time on an i7-12700KF and about 17x on an i7-4790 (RTF about 0.034–0.06). Thread count is not clearly stated, so this is likely multi-threaded. The project also claims int8 matched fp32 accuracy — [parakeet-tdt-0.6b-v3-fastapi-openai](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai)
- w2v-BERT 2.0 CTC (Kinyarwanda) exported to ONNX via onnx-asr. Measured RTF: about 7.0 for native transformers fp32, about 2.2 for ONNX fp32, about 1.35 for ONNX int8 (dynamic), with OMP_NUM_THREADS=6, on an unnamed CPU. The author says the host was "shared/contended" and calls these "upper bounds". fp32 weights are about 2.2 GB — [OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx](https://huggingface.co/OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx)
- Fast Conformer uses 8x downsampling (80 ms frames) instead of 4x. The encoder is 2.8x faster than Conformer (GPU, batch 128, 20 s clips) — [Rekesh et al. 2023, arXiv 2305.05084](https://arxiv.org/pdf/2305.05084v2). NeMo docs say about 2.4x faster than a regular Conformer encoder without significant quality loss — [NeMo featured models](https://docs.nvidia.com/nemo/speech/latest/asr/featured_models.html)
- Zipformer (LibriSpeech, Table 8). Params and GFLOPs: Zipformer-S 23.3M / 40.8 GFLOPs, M 65.6M / 62.9, L 148.4M / 107.7 (pruned transducer). E-Branchformer-L 148.9M / 284.4. Squeezeformer-L 236M / 333.7. Zipformer-L saves more than 50% FLOPs versus Conformer-L-class models. Internal stacks run at 50/25/12.5/6.25/12.5/25 Hz, and the output is 25 Hz (40 ms). Conformer runs at a fixed 25 Hz — [Zipformer, arXiv 2310.11230](https://arxiv.org/html/2310.11230v4). (The audio duration behind the GFLOPs figure is not stated in what I retrieved; Squeezeformer-style tables usually use 30 s input. Treat it as an assumption.)
- wav2vec 2.0 base needs about 13.27 GFLOPs for 1 s of audio. An 8-core CPU study reports 69.2–178.7 GFLOPs depending on wav2vec encoder size (streaming setup) — as summarised in search results pointing to [arXiv 2204.11934](https://arxiv.org/pdf/2204.11934) and related work (secondary, via search snippet; not verified in full text)
- wav2vec2-large (317M) is described as too inefficient for real-time production. A distilled version was 2x or more faster on CPU and GPU, at a 7% relative WER cost — [Shrinking Bigfoot, arXiv 2103.15760](https://arxiv.org/pdf/2103.15760)
- faster-whisper (CTranslate2), Whisper small, 8 threads on an i7-12700K (README benchmark on about 13 min of audio). int8 beam 5 took 1m42s with 1477 MB RAM, versus 2m37s with 2257 MB for fp32. Batched int8 took 51s with 3608 MB — [faster-whisper PyPI/README](https://pypi.org/project/faster-whisper). No single-thread or Whisper-base CPU numbers were found.
- The ONNX Runtime CPU int8 speedup depends on hardware. x86-64 with VNNI benefits most. On older hardware without int8 instructions, quantization overhead can make the model slower — [ONNX Runtime quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

### Inferences
- **Back-of-envelope encoder FLOPs per audio second (my estimates, 2 FLOPs per MAC, linear layers only, attention score cost small for ≤ 30 s chunks):**
  - XLS-R 300M / wav2vec2-large: 24 layers, d=1024, FFN 4096, 50 Hz. About 25 MFLOPs per frame per layer, so about 30 GFLOPs/s, plus about 4–5 GFLOPs/s for the CNN feature encoder and positional conv. Total **≈ 35 GFLOPs per audio second**.
  - w2v-BERT 2.0 (600M): 24 Conformer layers, d=1024, two macaron FFNs and a conv module. Mel features at 100 Hz are stacked by 2, so the encoder runs at 50 Hz (20 ms); the Kinyarwanda export reports an encoder "subsampling factor 1" over the stacked features. About 48 MFLOPs per frame per layer gives **≈ 55–60 GFLOPs per audio second**, roughly 2x XLS-R, which matches the 2x parameter count.
  - Parakeet / FastConformer 0.6B (d=1024, 24 layers, 12.5 Hz): **≈ 15 GFLOPs/s**. FastConformer ~110M (d=512, about 17 layers, 12.5 Hz): **≈ 2–3 GFLOPs/s**.
  - Zipformer-L/M/S: about 3.6 / 2.1 / 1.4 GFLOPs/s, if the paper's figures are for 30 s.
- **Single-thread throughput (estimate):** one modern x86 core sustains roughly 40–80 GFLOPS effective in fp32 GEMM (AVX2/AVX-512 FMA), and about 2–3x that for int8 GEMM with VNNI. That gives these rough single-thread RTF ranges:
  - w2v-BERT 2.0: fp32 ≈ 0.7–1.5 (risky), int8 ≈ 0.3–0.6.
  - XLS-R 300M: fp32 ≈ 0.45–0.9, int8 ≈ 0.2–0.4.
  - Parakeet 0.6B int8: ≈ 0.1–0.2, consistent with the 0.22 measured on an ARM A76.
  - Zipformer / FastConformer-110M int8: ≈ 0.02–0.06.

  These must be measured. The Kinyarwanda w2v-BERT int8 figure (RTF 1.35 with 6 contended threads) is far worse than this estimate. That is a red flag to benchmark w2v-BERT early on the target CPU with `intra_op_num_threads=1`, `inter_op_num_threads=1`, and ORT graph optimizations enabled.
- Runtime ranking for CPU, single thread (inference from the sources): ONNX Runtime and sherpa-onnx (which wraps ONNX Runtime with a C++ decoding loop) are the safe default. CTranslate2 is the best option for Whisper. OpenVINO is a credible alternative on Intel CPUs (see Q2). Native PyTorch eager is 2–3x slower (Kinyarwanda case: 7.0 vs 2.2 fp32).
- Whisper small/base is a poor fit:
  - It always encodes a 30 s window, so it wastes 3–4x compute at a 7–9 s median.
  - Its autoregressive decoder adds per-token cost and hallucination risk.
  - It has no simple n-gram LM fusion.
- The 7.4 s clip numbers are directly relevant, because the median utterance is 7–9 s. Do not take the RTF 0.028 "long audio with VAD" figures as representative.

### Gaps
- No clean single-thread x86 RTF was found for XLS-R 300M, w2v-BERT 2.0 or Zipformer in sherpa-onnx or ORT. All per-arch RTFs above are estimates except Parakeet-TDT on ARM.
- The OpenVINO single-thread speed for wav2vec2 was not retrieved (the notebook speed section was not in the fetched snippet).
- No CTranslate2 single-thread figure was found for Whisper small/base.

## Q2. Does int8 quantization hurt WER for wav2vec2 / w2v-BERT / Conformer? Pitfalls, static vs dynamic, w2v-BERT export

### Takeaway
Done carefully, int8 costs little accuracy: about 0.1 absolute WER for wav2vec2-base under OpenVINO/NNCF PTQ, and reports of int8 Parakeet matching fp32. The real risks are operator coverage (quantizing convolutions or attention softmax paths), AVX2 saturation, and missing speedups. w2v-BERT 2.0 exports fine to ONNX if the SeamlessM4T feature extractor is kept outside the graph and reimplemented in NumPy.

### Cited Findings
- wav2vec2-base-960h with OpenVINO NNCF post-training int8 quantization: WER 0.0530 (PyTorch) → 0.0539 (INT8), a 0.09 absolute degradation — [OpenVINO wav2vec2 quantization notebook](https://docs.openvino.ai/2024/notebooks/speech-recognition-quantization-wav2vec2-with-output.html)
- In the ONNX Runtime dynamic int8 path on another speech model (TTS), WER went from 0.028 to 1.11 (broken), at 2.09x the fp32 latency (slower). Restricting int8 to MatMul ops, with convolutions kept in fp32, preserved quality — [arXiv 2609.28974](https://arxiv.org/pdf/2609.28974) (TTS, not ASR; architecture-specific)
- An early wav2vec 2.0 quantization study got a much smaller model but no significant speedup, which it attributed to dequantization overhead in multi-head attention — [Shrinking Bigfoot, arXiv 2103.15760](https://arxiv.org/pdf/2103.15760)
- ESPnet-ONNX: quantization gave CPU speedups for Transformer ASR models with little WER loss, but did not reduce runtime memory — [ESPnet-ONNX, arXiv 2209.09756](https://arxiv.org/pdf/2209.09756)
- w2v-BERT 2.0 CTC ONNX export:
  - The graph input is pre-computed features, `features (B,T,160)` with `features_lens`; the output is CTC log-probs.
  - `SeamlessM4TFeatureExtractor` stays outside the graph: Kaldi-style log-mel, Povey window, per-utterance mean/variance normalisation, 2-frame stacking to 160 dims.
  - onnx-asr's NumPy preprocessor reproduces it with about 6e-5 max absolute error.
  - fp32 ONNX matches native greedy CTC. Dynamic int8 shows "small, expected degradation", not quantified.

  Source: [OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx](https://huggingface.co/OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx)
- Xenova's base w2v-bert-2.0 ONNX: the quantized file is about 586 MB versus about 2.3 GB fp32. Optimum is recommended for conversion — [Xenova/w2v-bert-2.0 onnx files](https://huggingface.co/Xenova/w2v-bert-2.0/tree/main/onnx). A community thread on exporting a fine-tuned w2v-bert-2.0 is at [facebook/w2v-bert-2.0 discussion #29](https://huggingface.co/facebook/w2v-bert-2.0/discussions/29).
- A w2v-BERT 2.0-frontend E-Branchformer (European Portuguese) is exported with fp32 bit-exact to PyTorch. The int8 AED decoder is 40 MB versus 127 MB fp32 — [OpenVoiceOS inesc-id ebranch AED](https://huggingface.co/OpenVoiceOS/inesc-id-ebranch-w2vbert2-ep-aed-onnx)
- ONNX Runtime guidance:
  - Dynamic quantization is recommended for transformers and RNNs; static for CNNs.
  - Run the transformer optimizer first so ops fuse into QAttention.
  - Try per-channel if accuracy drops. Per-channel on AVX2/AVX-512 without VNNI generally needs `reduce_range` (7-bit weights).
  - U8S8 on AVX2/AVX-512 uses VPMADDUBSW, which can saturate. If accuracy drops sharply, use reduce_range or U8U8. VNNI is not affected.
  - S8S8 QDQ is the recommended default. S8S8 QOperator is slow on x86.
  - Pre-processing optimization cannot output models over 2 GB, which matters for fp32 w2v-BERT at 2.3 GB, so use external data format.

  Source: [ORT quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- Community int8 Parakeet-TDT-0.6B-v3 is claimed to match fp32 accuracy on the author's benchmark — [parakeet-tdt-0.6b-v3-fastapi-openai](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai)

### Inferences
- Recommended recipe:
  1. `quantize_dynamic` with `op_types_to_quantize=['MatMul']` (plus Gemm). Keep the wav2vec2 CNN feature encoder, the large grouped positional Conv1d, Conformer depthwise convs and LayerNorms in fp32. These are a small share of FLOPs (CNN about 10–15% for wav2vec2; none for w2v-BERT, which takes mel input), so speed loss is small.
  2. Enable per-channel weights.
  3. Validate WER/CER on dev before and after.
  4. If the target CPU lacks VNNI, test `reduce_range=True`.
- Static (calibrated) activation quantization is not worth the risk for attention models. Dynamic MatMul int8 gets most of the speed.
- w2v-BERT 2.0: with mel features computed outside, there is no conv feature extractor to worry about, only the Conformer conv modules. One way to save more space is to drop the top layers. Many w2v-BERT CTC fine-tunes use fewer layers, which cuts compute linearly; this needs a WER check.
- Weight budget: w2v-BERT int8 ≈ 590–620 MB, leaving about 380 MB for the LM. XLS-R 300M int8 ≈ 320 MB. Parakeet 0.6B int8 ≈ 630 MB. All fit the 1000 MB cap; fp32 w2v-BERT (2.3 GB) does not. A mixed-precision export (MatMul int8, rest fp32) adds little, since most weights are in MatMuls.
- For tonal output, quantization errors may hit low-frequency diacritic tokens more than base letters. Measure diacritic/tone error separately, not just WER (hypothesis, unsourced).

### Gaps
- No published WER delta for int8 w2v-BERT 2.0 or XLS-R 300M under ORT dynamic quantization was found. Only "small degradation" (qualitative) and the wav2vec2-base OpenVINO figure.
- I did not verify which exact ops ORT `quantize_dynamic` covers by default (the docs point to `registry.py`).

## Q3. Memory: peak RAM with 300M–600M int8 models in ONNX Runtime; long-audio chunking

### Takeaway
Weights are about 0.3–0.65 GB in int8. Activations are the risk: full self-attention at 50 Hz on a 100 s utterance produces 5,000×5,000 score matrices. That is about 1.6 GB per layer for 16 heads in fp32, which can blow the 2 GB limit. Chunk long utterances (≤ 20–30 s windows with overlap, or VAD splitting), and control the ORT CPU arena.

### Cited Findings
- ORT GitHub issue: with default arena settings, memory rose from about 200 MB to about 6 GB. Setting `enable_cpu_mem_arena=False` fixed it at some latency cost. The default extend strategy (`kNextPowerOfTwo`) can over-allocate; `kSameAsRequested` is the alternative — [onnxruntime #11627](https://github.com/microsoft/onnxruntime/issues/11627); [mintlify mirror of ORT memory docs](https://mintlify.wiki/microsoft/onnxruntime/performance/memory-optimization) (unofficial mirror)
- ORT intermediate-tensor memory keeps growing with variable-length inputs and peaks after the longest sequence — [TurboTransformers, arXiv 2010.05680](https://arxiv.org/pdf/2010.05680)
- Quantization did not reduce runtime memory in ESPnet-ONNX experiments, since activations dominate — [ESPnet-ONNX, arXiv 2209.09756](https://arxiv.org/pdf/2209.09756)
- faster-whisper small int8: 1477 MB RAM versus 2257 MB fp32 (8 threads, beam 5) — [faster-whisper](https://pypi.org/project/faster-whisper)
- sherpa-onnx's long-audio path uses VAD segmentation (the Obama 334 s example runs "with VAD") — [sherpa-onnx NeMo transducer models](https://csukuangfj.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)

### Inferences
- Attention memory estimate (mine), heads × T² × 4 bytes per layer:
  - 50 Hz model (XLS-R, w2v-BERT): 100 s gives T=5000, so about 1.6 GB. 30 s gives T=1500, about 144 MB. 20 s gives T=1000, about 64 MB.
  - FastConformer at 12.5 Hz: 100 s gives T=1250, about 100 MB, so it can process 100 s whole. FastConformer also offers limited-context/local attention for long audio (from the FastConformer paper title, "linearly scalable attention").
- Chunking: split utterances longer than about 25 s at low-energy points (or with Silero/sherpa VAD), or use fixed windows with 1–2 s overlap and merge CTC posteriors. A Conformer has global context, so each chunk loses some context; small WER impact is expected at ≥ 15 s windows (assumption).
- Set `enable_cpu_mem_arena=False` (or `kSameAsRequested`) and `enable_mem_pattern=False` for variable-length inputs. Test peak RSS with `/usr/bin/time -v` on the longest test utterance. Expected peak for w2v-BERT int8 with ≤ 30 s chunks: about 0.6 GB weights + ORT and Python overhead (about 150–300 MB) + activations (about 0.2–0.4 GB) ≈ 1.0–1.3 GB (estimate). Add the KenLM model if loaded into RAM rather than mmapped.
- Do not keep both a PyTorch and an ORT copy of the model in the same process. Do not import torch at inference if it is avoidable: it adds hundreds of MB RSS and 1–3 s of import time (general knowledge, not sourced).

### Gaps
- No published measured peak-RSS figure for a 300M–600M int8 wav2vec2/w2v-BERT ORT session on long audio was found.

## Q4. CTC beam search + KenLM on CPU: tools, speed, WER gains, LM size

### Takeaway
For CTC, torchaudio's flashlight-text decoder is the fastest single-thread option. pyctcdecode is the easiest and supports BPE plus hotwords, at higher cost for large beams. k2/sherpa HLG is the third route. n-gram LMs usually help low-resource African ASR, sometimes a lot (Luganda XLS-R 42.9 → 20.7% WER at 100 h), but can hurt when the LM text is mismatched (Bemba). An LM built from Fongbe text will be small (tens of MB at most), so size is not the constraint.

### Cited Findings
- TorchAudio + Flashlight vs pyctcdecode vs NeMo decoders:
  - Setup: wav2vec 2.0 base (100 h), LibriSpeech dev-other, KenLM 3-gram, single thread on Intel E5-2698, KenLM mmap disabled.
  - Flashlight is "an order of magnitude" faster at low WERs and scales better with larger beams.
  - It supports lexicon and lexicon-free decoding, character and word-piece tokens, and KenLM; parameters include beam size, beam threshold, LM weight and word insertion score.

  Source: [PyTorch blog: fast beam search decoding](https://pytorch.org/blog/fast-beam-search-decoding-in-pytorch-with-torchaudio-and-flashlight-text/). The TorchAudio 2.1 paper repeats this on test-other with a 4-gram (single-thread Xeon E5-2696 v3) — [arXiv 2310.17864](https://arxiv.org/pdf/2310.17864). Both benchmarks are by the TorchAudio team.
- Flashlight does not support word boosting (hotwords); pyctcdecode does — [FlexCTC, arXiv 2508.07315](https://www.arxiv.org/pdf/2508.07315)
- pyctcdecode:
  - Takes KenLM `.arpa` or `.bin`.
  - Auto-detects BPE vocabularies while the LM stays word-based.
  - Supports hotwords with a weight.
  - Batch decoding uses a multiprocessing pool, which is not usable under a 1-thread rule.
  - Claims better accuracy and speed than "an industry standard C++ decoder" at beam ≥ 10.
  - Example alpha=0.5, beta=1.0; non-English users should tune them.

  Source: [pyctcdecode README](https://github.com/kensho-technologies/pyctcdecode)
- African-language benchmark, 13 languages (arXiv 2512.10968):
  - LM decoding improves results in most languages, especially below 50 h of training data.
  - XLS-R + 5-gram KenLM on Luganda: 93.35 → 83.61% WER at 1 h, and 42.87 → 20.68% at 100 h.
  - Gains vary a lot by language, and some cases regress when the LM corpus is poorly aligned with the target domain.

  Source: [Benchmarking ASR Models for African Languages](https://arxiv.org/html/2512.10968v1)
- Bemba (19 h): the n-gram LM gave slightly worse performance. The authors suggest that collecting more transcribed audio may be the better investment — [Liu et al., ACL Findings 2024](https://aclanthology.org/2024.findings-acl.13.pdf)
- Code-switched African languages with wav2vec2 and transcript-trained KenLM: trigram WER 22.1–23.4 versus bigram 26.7–30.6 — [arXiv 2311.15077](https://arxiv.org/pdf/2311.15077)
- A transformer LM beat n-grams for ASR integration in only one language in a 2025 study of under-resourced languages — [LM4UC 2025](https://preview.aclanthology.org/fix-sig-urls/2025.lm4uc-1.1.pdf)
- KenLM data structures:
  - **probing** is a hash table with 64-bit keys: the fastest, but uses the most memory.
  - **trie** uses bit-level packing: the least memory, somewhat slower.
  - `build_binary` produces an mmap-able binary.
  - `lmplz` estimates modified Kneser-Ney models on disk.

  Source: [KenLM README](https://github.com/kpu/kenlm/blob/master/README.md)
- icefall LibriSpeech results: plain CTC decoding 2.40/5.66 versus HLG "1best" 2.46/5.11 (test-clean/test-other). HLG mostly helps the harder set — [icefall LibriSpeech RESULTS](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/RESULTS.md)

### Inferences
- **Speed cost (estimate):** flashlight lexicon-free decoding on a ~40–80 token character vocabulary, beam 20–50, 3–4-gram KenLM, 50 Hz frames costs on the order of 0.01–0.05 RTF single-thread. pyctcdecode (pure Python plus KenLM) at beam 50–100 is more like 0.05–0.3 RTF. Use `prune_history`, a token-pruning threshold, and greedy-collapse blank-heavy frames first. A 12.5 Hz (FastConformer) or 25 Hz (Zipformer) model has 4x or 2x fewer frames, so decoding is proportionally cheaper. All of this needs measurement.
- **Word vs subword/syllable LM for Fongbe:**
  - Fongbe words are short, largely monosyllabic, and tone-marked, and the text corpus is small. A word 3–5-gram KenLM over tone-marked words is the standard first try.
  - A lexicon-constrained flashlight decoder would forbid OOV words. With little text that is risky, so prefer lexicon-free decoding plus a word LM (pyctcdecode-style with unigram list) or a character/syllable n-gram (6–10-gram over characters including tone diacritics).
  - The character LM can directly model tone-mark sequences, which may help diacritic accuracy.
  - Recommendation: test both a word 4-gram and a character 8-gram on dev, and tune alpha/beta by grid search.
- **Tone marks and tokenisation:** NFC versus NFD normalisation matters. With NFD, tones are separate combining tokens: a smaller vocabulary, but more CTC steps. With 80 ms FastConformer frames, a character-level CTC with NFD tones could break the CTC length condition on fast speech. The FastConformer authors switched to BPE for exactly this reason at 8x subsampling ([arXiv 2305.05084](https://arxiv.org/pdf/2305.05084v2)). So 80 ms frames need BPE or syllable units, or NFC characters. This is a strong argument for 20–40 ms models (w2v-BERT, XLS-R, Zipformer) with character CTC.
- **LM size:** Fongbe text available is likely a few MB, so an unpruned 4-gram ARPA would be well under 100 MB. KenLM trie binary with 8-bit quantization (`build_binary -q 8 -b 8 trie`) typically shrinks it by several times (general KenLM knowledge; the flags were not verified in a fetched source). Size is not a constraint at 1000 MB total. Pruning with `lmplz --prune 0 1 1` is mainly for generalisation, not size.
- If LM text comes from the training transcripts only, watch overlap with the test domain. The Bemba and African-benchmark regressions show a mismatched LM can hurt, and a too-high alpha over-favours LM text.

### Gaps
- No measured single-thread "decoder seconds per audio second" was found for pyctcdecode or flashlight. The blog gives plots only, without numeric values in text.
- No Fongbe-specific LM-fusion results were retrieved here; check the ALFFA/FFSTC Fongbe literature (other researchers' scope).
- sherpa-onnx HLG decoding for offline CTC: I found no documentation of speed or availability in the retrieved pages. The docs show LM config (scale plus model) for transducer `modified_beam_search` and hotwords for transducers only — [sherpa hotwords doc](https://github.com/k2-fsa/sherpa/blob/master/docs/source/onnx/hotwords/index.rst)
- KenLM quantization flags (`-q`, `-b`, `-a`) and bytes per n-gram could not be fetched (the kheafield.com structures page failed).

## Q5. Transducer (TDT/RNN-T) vs CTC on CPU; Python startup and loading

### Takeaway
On the same encoder, transducers usually give lower WER than CTC: Zipformer-M 4.79 vs 6.02 test-other, about 20% relative. On CPU the extra predictor/joiner cost is small if the decoding loop runs in C++ (sherpa-onnx); TDT skips frames, which makes it even cheaper. External n-gram LM fusion is much easier and more mature for CTC, though. For a low-resource tonal language where an LM may matter, CTC + KenLM is the lower-risk path. A transducer is attractive only if the team trains with k2/NeMo and deploys with sherpa-onnx. Python startup and model loading cost seconds against a 21.8 h budget, so they are irrelevant.

### Cited Findings
- Zipformer on LibriSpeech test-other: CTC versus pruned transducer is 6.91 vs 5.73 for S, 6.02 vs 4.79 for M, and 5.70 vs 4.63 for L, at identical encoder GFLOPs. CTC/AED attention rescoring narrows the gap (4.59 for L) — [Zipformer, arXiv 2310.11230](https://arxiv.org/html/2310.11230v4)
- sherpa-onnx Parakeet-TDT-0.6B int8: decoder 6.9–12 MB and joiner 1.7–6.1 MB, versus a 622 MB encoder. The encoder dominates compute, and the whole system runs at RTF 0.22 on one A76 core — [sherpa-onnx NeMo transducer models](https://csukuangfj.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)
- Parakeet is a FastConformer encoder with CTC, RNN-T or TDT decoders — [NeMo featured models](https://docs.nvidia.com/nemo/speech/latest/asr/featured_models.html)
- In sherpa-onnx, hotwords and LM scale are exposed for transducer `modified_beam_search` — [sherpa hotwords doc](https://github.com/k2-fsa/sherpa/blob/master/docs/source/onnx/hotwords/index.rst)
- The ESPnet-ONNX and onnx-asr ecosystems provide lightweight NumPy+ORT inference without torch — [onnx-asr usage in OpenVoiceOS models](https://huggingface.co/OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx); [ESPnet-ONNX](https://arxiv.org/pdf/2209.09756)

### Inferences
- **CTC + KenLM (recommended default):**
  - Simplest to export (one ONNX graph).
  - Decoder is independent of the acoustic model, so the LM can be swapped and alpha/beta tuned offline on cached logits. This is very fast to iterate: cache dev logits once, then sweep LM settings in minutes.
- **TDT/RNN-T:**
  - Better standalone accuracy.
  - The greedy loop in Python has per-token ORT call overhead (about 50–200 µs per call; estimate). Use sherpa-onnx's C++ loop.
  - n-gram shallow fusion for transducers is less standard and can need LODR/ILME tricks.
- **Startup:** `import onnxruntime` plus `numpy` takes well under 1 s. Creating an ORT session for a 600 MB int8 model takes a few seconds (graph optimisation). Optionally save the optimised model with `optimized_model_filepath` to skip re-optimisation. KenLM binary loads near-instantly via mmap (trie/probing binary), whereas ARPA loading can take tens of seconds, so always ship a binary. Avoid importing torch/transformers at inference if feature extraction can be done in NumPy.
- **Thread pinning:** set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, ORT `intra_op_num_threads=1`, `inter_op_num_threads=1`, and `execution_mode=ORT_SEQUENTIAL`. Also ensure NumPy/BLAS does not spawn threads, or the "one thread" rule may be violated.
- **Processing order:** process utterances one at a time (batch 1), so no padding is wasted. Optionally sort by length to keep the arena stable.
- **Suggested sizing:**
  - With w2v-BERT 2.0 fine-tuned: int8 (MatMul-only) at about 600 MB, plus a word or character KenLM at ≤ 100 MB. Benchmark single-thread RTF on day 1. If above about 0.5, drop to 12–16 layers or switch to XLS-R 300M.
  - Fallback/ensemble: a Zipformer or FastConformer 100–150M CTC, about 150 MB int8 at RTF ≈ 0.05.

### Gaps
- No published single-thread CPU comparison of TDT versus RNN-T versus CTC on the same FastConformer encoder was found.
- No measured ORT session-creation time for a 600M int8 model was found.
