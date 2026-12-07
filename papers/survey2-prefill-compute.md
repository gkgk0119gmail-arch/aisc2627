# Survey 2: training-free ways to cut the compute of prefilling the BOOK tokens

Written 2026-12-07. Scope: 2023-2026 papers on reducing prefill compute for the non-final prompt tokens of
Qwen3.5-9B (24 GDN + 8 attention layers at indices 3,7,...,31), whose only observable effects are their K/V in the
attention layers and the GDN recurrent state. Not repeated here: anything in the other notes of this directory, FP8 KV,
block-sparse / mean-field prefill attention, INT8 QK/PV, KIVI, n-gram drafting.

## How to read the evidence tags

- **[R]** full text fetched and read through an automated page reader (it extracts and summarises; numbers below are
  the ones it quoted from tables/sections). Good enough to decide what to test; re-open the table before citing a
  number in a report.
- **[A]** abstract, poster page or search snippet only. Mechanism is known, numbers are the authors' headline claims.
- **[M]** from memory, not re-read in this pass.
- **[I]** my own inference or arithmetic, not from any paper.

## One-paragraph conclusion

The only family with direct evidence on our architecture is **late-layer cache fill** (POP, RidgeFill): run the book
tokens through the first S layers only, and build the K/V (and GDN state) of layers >= S from the layer-S hidden
state. One preprint (RidgeFill) measured exactly this on Qwen3.5-9B. Filling the last 10 layers (S=22) kept needle
retrieval at 100.0 % and cost +0.016 nats on novel tokens; filling the last 20 (S=12) dropped needle retrieval from
99.8 % to about 80 %. The second usable family is **static "triangle" / streaming attention in selected deep layers**
(TriangleMix, SWAA, LightTransfer): book-token queries attend only to a sink plus a local window in some layers while
the final tokens keep full attention. It is near-lossless on dense 7-8B models for a model-specific subset of layers,
fails when applied to all layers, and has never been tested on a hybrid. Everything else is query-dependent token
dropping (cannot be shared by six different questions), decode-only, needs training, or is measurably worse.
A recurring lesson that contradicts our earlier rejection criterion: per-layer tensor error does not predict output
change in deep layers (POP: value-cache cosine as low as 0.46 with task scores within 1-2 points). Deep-layer
approximations must be judged end to end, and on the verbatim-retrieval requests specifically.

---

## 1. Layer-wise early exit / late-layer fill for context tokens

### 1.1 RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill [R]
- URL: https://arxiv.org/abs/2611.09709 (Johnston, Smith; arXiv preprint, Nov 2026, 50 pages, not peer reviewed).
- Mechanism: layers 0..S-1 run exactly for all prompt rows. For prefix rows in layers >= S, the layer input is
  predicted from the split-layer state with a per-layer affine map x_l ~ A_l x_S + b_l (full d x d ridge regression,
  closed form, fitted on ~840k calibration rows from 71 documents). Only the K/V projection (attention layers) or the
  recurrent-state update (Gated DeltaNet layers) is computed from the predicted input; attention, read-out and MLP are
  skipped. The last T prompt tokens (4,096, or 2,048 on one model) and all generated tokens run full depth. Optional:
  a subset of prefix rows is run exactly in the late layers ("rows").
- Training-free: yes (closed-form fit, no gradient steps, weights untouched; A_l and b_l are extra matrices applied to
  activations).
- Models: Llama-3.1-8B, Qwen3-8B, **Qwen3.5-9B (hybrid, 32 layers, 3 GDN per attention layer, QK-norm)**,
  Qwen3.8-27B (hybrid, 64 layers), Qwen3.8-Flash-Next (hybrid MoE, 48 layers).
- Quality on Qwen3.5-9B (reference study, 126 evaluation documents up to 128K tokens, 4,096-token exact tail):
  - Novel-token delta-NLL vs exact, nats/token, RidgeFill / identity fill / no fill (Table 17):
    S=8: +0.033 / +0.032 / +0.056; S=12: +0.024 / +0.023 / +0.046; S=16: +0.017 / +0.015 / +0.045;
    S=20: +0.008 / +0.006 / +0.026; POP-native (S=22, one-token tail, identity): +0.016.
  - RULER needles located in the filled region, S=12: exact 99.8 (8K-32K, n=139), identity 80.4, RidgeFill 83.6
    (paired difference +3.3 points, CI [-1.3, +7.8]). 8K-64K: 99.9 / 78.1 / 81.4.
  - POP-native split S=22: needle retrieval **100.0** at 8K-32K; key-token delta-NLL +0.235.
  - "Key tokens" (loss rises > 2 nats when context is cut to the last 4,096 tokens), S=12: RidgeFill +1.201,
    identity +1.548, no fill +2.760 nats.
  - Greedy-decode agreement at S=12: RidgeFill 98.2 %, identity 97.7 %, no fill 96.8 %.
  - Question-aware exact rows (top 10 % of prefix rows by attention from the last 64 prompt tokens, read in layers
    3/7/11): retrieval back to 99.8; key-token loss 0.431. With the question hidden from the selector: 85.8.
    Random rows: 81.5. Longer exact tail of the same cost: 83.3.
  - Reusing a cache built for question 1 on question 2 (same needle template): 86.0 without rows, 100.0 with rows;
    authors call this test weak.
  - Splice analysis at S=12: exact K and V in the five upper attention layers remove 91.5 % of the novel-token loss
    (keys alone 25.8 %, values alone 52.0 %); the rest is GDN state error.
  - Retrieval was NOT measured at S=16 or S=20. No summarization / ROUGE result on any model. No speed measurement on
    Qwen3.5-9B (only on the 27B and Flash-Next).
- Quality on other models: Qwen3.8-27B, S=16 of 64: RULER 85.69 -> 84.51 at 16K, 87.85 -> 86.42 at 32K, but
  common-word extraction (an aggregation task) fell 10.0 and 13.5 points; LongBench v2 38.57 -> 37.18 (CI through
  zero). Llama-3.1-8B: fitted map is worse than identity at S=8 and S=12 (+1.006 vs +0.505 nats at S=12) and only
  good from S=16 (+0.085). An earlier configuration passed the authors' own needle suites 96/96 yet scored 8/20 and
  6/20 on RULER multikey tasks.
- Speed: Qwen3.8-27B on one A100 40 GB (llama.cpp): TTFT 12.97 -> 10.38 s at 16K (1.25x), 128.1 -> 100.0 s at 120K
  (1.28x), against an analytic ceiling of 1.43x-1.72x; authors did not profile the gap. Flash-Next in vLLM: 1.50x at
  9K, 1.54x at 16K, 1.60x at 32K (85-92 % of ceiling). Ceiling formula: cost ratio r = S/L + (1 - S/L) T/N.
- Applies to us: yes, directly; it is the only paper that tested our model. Takeaways: (a) on Qwen3.5-9B the fitted
  map adds little over identity fill, so start with identity; (b) the safe region reported is S >= 20-22; (c) the
  metric that breaks first is verbatim retrieval of prefix content, which is 3 of our 6 requests; (d) question-aware
  rows are not usable at book-prefill time because six questions share the cache.

### 1.2 POP: Prefill-Only Pruning for Efficient Large Model Inference [R]
- URL: https://arxiv.org/abs/2602.03295 (He, Fu, Wang, Li; Findings of ACL 2026).
- Mechanism: during prefill the last third of the layers is skipped for prompt tokens x_1..x_{N-1}; the hidden state of
  the last kept layer is passed unchanged, and each skipped layer's own norm + K/V projections are applied to it to
  fill that layer's cache (projection cost < 5 % of the skipped blocks). The last prompt token is treated as the first
  decode step and runs full depth. Decode always uses the full model. A "virtual gate" importance analysis shows deep
  layers matter for next-token prediction but have near-zero importance for context encoding.
- Training-free: yes. No calibration at all.
- Quality (Llama-3.1-8B 31.25 % of layers, Qwen3-VL-8B and Gemma-3-12B 33.3 %; Table 1): Llama average 70.19 ->
  68.47 (GSM8K 79.68 -> 77.26, HumanEval 68.29 -> 64.63, MultiFieldQA 54.57 -> 52.88, HotpotQA 55.66 -> 53.48);
  Qwen3-VL average 74.00 -> 73.16; Gemma-3 63.07 -> 62.95. No summarization / ROUGE task.
- Depth sweep (Qwen3-VL, GSM8K / HotpotQA; Table 4): 0 % 81.50 / 65.49; 20 % 83.09 / 65.46; 25 % 82.34 / 65.81;
  33 % 80.21 / 63.13; 40 % 80.82 / 61.69; 50 % 78.54 / **34.69**; 60 % 38.51 / 5.45. The cliff is sharp and hits
  long-context QA before reasoning.
- Ablations (Table 3): pruning shallow layers 0.15 / 0.00; interleaved layers 56.48 / 6.81; no per-layer K/V
  projection 2.05 / 1.18; no boundary handling of the last token 77.33 / 11.45.
- Drift (Appendix A): hidden-state cosine falls to 0.71 and value-cache cosine to 0.46 while attention-output cosine
  stays above 0.96.
- Speed (A100, batch 8): 1.22x-1.36x TTFT on Llama-3.1-8B for 32-2048 tokens, up to 1.37x on Gemma-3. At 32K
  (batch 1) combined with FlexPrefill: 1.54x with HotpotQA 54.34 / MultiFieldQA 53.42 vs full 57.83 / 56.00.
- Applies to us: yes. Layers must be the contiguous deepest block; the last prompt token (for us: the whole final
  chunk) must be exact.

### 1.3 SwiftKV [R]
- URL: https://arxiv.org/abs/2410.03960 (Qiao, Yao, Rajbhandari, He; EMNLP 2025).
- Mechanism: prompt tokens skip layers > l; K/V of later layers come from layer l's output. Requires distilling the
  Q/K/V projections of the later layers (680M tokens, about 3 h on 8 H100 for Llama-3.1-8B).
- Training-free: **no**. No training-free ablation in the paper.
- Quality (Llama-3.1-8B, average of 7 short benchmarks): baseline 73.71; 25 % 73.59; 50 % 72.70; 62.5 % 66.09. No
  long-context or summarization task. Qwen has lower cross-layer similarity at 50-75 % depth and degrades more.
- Speed: 1.8-1.9x batch throughput at 128K input on Llama-3.1-8B.
- Applies to us: no (weight modification). Useful only as the trained ceiling: 50 % skip is roughly free with
  training. RidgeFill reports the released SwiftKV checkpoint ties its ridge map on long-document loss.

### 1.4 AdaSkip [R]
- URL: https://arxiv.org/abs/2501.02336 (AAAI 2025).
- Mechanism: skips individual attention / FFN sublayers ranked by input-output cosine similarity, for all tokens, in
  prefill and decode. Training-free.
- Quality (Llama-3.1-8B): GovReport / MultiNews ROUGE-L 34.2 / 25.8 -> 30.9 / 24.0 at 8 skipped sublayers and
  17.5 / 19.1 at 16. Measured prefill speedup 1.09x and 1.22x.
- Applies to us: no. -10 % ROUGE for 1.09x; skipping for decode tokens too is what hurts.

### 1.5 DASH: Delta Attention Selective Halting [R]
- URL: https://arxiv.org/abs/2604.18103.
- Mechanism: at layer 0.4 L, tokens whose attention update has the smallest L2 norm are halted; they skip attention
  and FFN in all later layers with hidden state frozen (token-wise identity fill). Query-independent score.
  Training-free.
- Quality (Qwen2.5-7B-1M, 40 % of tokens halted): LongBench-E 48.87 -> 46.76; LooGLE 22.69 -> 19.94. Measured
  speedup 1.74x (FlashAttention). The paper's own text and tables disagree in places.
- Applies to us: weakly. -4.3 % and -12 % relative; worse than layer-wise fill at equal savings. Reject.

### 1.6 Trained variants, for completeness [A]/[M]
KV Prediction (Horton et al., 2024, auxiliary model predicts the KV cache), YOCO (decoder-decoder, cache once),
TokenGate (arXiv 2610.26754, learned token pruning), SPEED (Oh et al., 2026). All need training. Not applicable.

---

## 2. Token dropping / merging during prefill

All of the following select tokens with attention from the END of the prompt, i.e. from the question. Our book prefix
is computed once and reused by six different questions, so none can be applied at book-prefill time. Numbers are kept
because they bound what query-aware dropping achieves on summarization.

| Paper | Tag | Mechanism | Summarization quality | Speed |
|---|---|---|---|---|
| FastKV, arXiv 2502.01068 | [R] | Full context to layer 15 (Llama-3.1-8B), then only top 20 % tokens (attention from the last 8 tokens) propagate | GovReport 35.13 -> 30.28 / 28.15, MultiNews 27.25 -> 22.93 / 21.91 (20 % / 10 % KV) | up to 1.82x prefill |
| SlimInfer, arXiv 2508.06447 | [R] | Prune hidden-state blocks at layers 10 / 20 / 30 to 8k / 4k / 2k tokens, scored by the last 4 query vectors | GovReport 35.21 -> 34.99, QMSum 25.49 -> 24.77, MultiNews 27.23 -> 27.10 (Llama-3.1-8B) | up to 2.53x TTFT at 32K |
| SPTS "Probe and Skip", arXiv 2601.13155 | [R] | Last-token attention probe picks active tokens per layer from layer 10; low-rank proxy FFN | GovReport 34.99 -> 33.49, QMSum 25.26 -> 24.73 (Llama-3.1-8B) | 1.68x avg, 2.46x at 32K |
| CutAttn, NeurIPS 2026 poster | [A] | Chunk pruning at "cognitive transition layers" found by inter-layer JS divergence | "preserves full-attention accuracy" (abstract only) | up to 2.02x at 128K |
| GemFilter, LazyLLM, PyramidInfer | [A]/[M] | Early-layer filter and rerun; progressive pruning | not re-read | - |
| KVzip, arXiv 2505.23416 | [A] | Query-agnostic eviction scored by having the model reconstruct the context | negligible loss at 3-4x KV reduction | needs an EXTRA pass over the context, so prefill gets slower |

- Query-agnostic merging or pooling of far-context hidden states during prefill: **nothing credible found** for text
  LLMs. KV merging papers (WeightedKV, KVMerger, ZSMerge) compress memory after the K/V are computed and save no
  prefill compute.
- Direct evidence that dropping is worse than filling: RidgeFill's "no fill" arm on Qwen3.5-9B costs about 2x the
  novel-token loss of identity fill at every split (S=12: +0.046 vs +0.023). FastKV's summarization drop (-14 to -20 %
  relative on GovReport) shows the cost of removing 80 % of tokens from layer 15 on.

---

## 3. Attention approximations for diffuse attention

### 3.1 TriangleMix [R]
- URL: https://arxiv.org/abs/2507.21526 (Findings of ACL 2026).
- Mechanism: a static pattern. In selected layers, every query row except the last ones attends only to sink tokens
  (8) plus a sliding window (512); the "Middle Q-K" block (context queries against far context keys) is skipped. The
  last rows keep full attention to all keys. Attention cost in those layers becomes linear. Layers are selected with a
  one-off gradient probe on a mask over the Middle Q-K block (100 samples of ~2,000 tokens); the L_tri layers with the
  lowest gradient are converted. Motivation: the Middle Q-K block carries high attention mass but near-zero gradient
  to the output in many layers ("decoding-time contribution sparsity").
- Training-free: yes (probe is one backward pass; forward ablation would do).
- Quality: L_tri = 16 of 32 for Llama-3.1-8B: RULER average 90.4 -> 90.2 (128K: 78.1 -> 77.5); LongBench average
  54.8 -> 54.5; GovReport 34.4 -> 34.3; MultiNews 25.6 -> 25.8; passage retrieval 99.7 -> 98.3.
  Qwen2.5-7B tolerates only L_tri = 8 of 28: LongBench 46.8 -> 46.1, passage retrieval 99.3 -> **89.3**.
  All layers converted: RULER 90.4 -> 72.7 (Llama-3.1-8B). At L_tri = 20 Llama keeps 99.7 % of RULER 64K.
- Speed: per-layer attention 750 ms -> 49 ms at 128K (15.3x); end-to-end TTFT -12 % at 32K, -23 % at 64K, -32 % at
  128K with half the layers converted.
- Caveats: L_tri tuned on the same benchmark it is evaluated on; multi-question reuse not tested; hybrids not tested.
- Applies to us: yes, structurally a perfect fit. The pattern for the book tokens does not depend on the question, the
  final chunk keeps full attention, and in a chunked prefill it is only a shorter key range for the chunk. Unknown is
  which of our 7 active attention layers tolerate it.

### 3.2 SWAA: Sliding Window Attention Adaptation [R]
- URL: https://arxiv.org/abs/2512.10411.
- Mechanism: recipes to run full-attention models with sliding-window attention: SWA during prefill only with full
  attention in decode ("FA decode"), keep the first k tokens, keep full attention in a subset of layers, plus optional
  fine-tuning.
- Training-free rows (Qwen3-4B thinking, LongMemEval, full attention = 73.0; Table 1): SWA 2k in all layers + FA
  decode: 11.8. Plus keep-first-100: 50.0. Plus full attention in odd layers: 68.8 (window 2k), 73.0 (4k), 71.6 (8k).
  RULER for the best training-free rows: 58.0-67.2 (thinking); the full-attention RULER baseline for this model was
  not extracted, so the size of that gap is unknown. Even layers instead of odd:
  32.2 vs 59.2. On Llama-3.1-8B and Qwen3-30B-A3B the better parity is reversed.
- Speed (H100, vLLM, 128K): SWA prefill + FA decode gives 1.7x throughput; with half the layers full attention less.
- Applies to us: as a warning. Windowing all attention layers collapses; interleaved choices are model-specific and
  fragile; keeping the first tokens visible matters a lot (11.8 -> 38.2 with only 10 tokens).

### 3.3 LightTransfer [A]
- URL: https://arxiv.org/abs/2410.13846 (TMLR 2025). Replaces full attention by streaming attention in "lazy" layers
  (half of them), claimed < 1.5 % LongBench drop and up to 2.17x throughput. SWAA's reimplementation found its layer
  choice unstable and counterproductive on Qwen3-4B. Supports 3.1 only in principle.

### 3.4 MagicPIG [R]
- URL: https://arxiv.org/abs/2410.16179 (ICLR 2025).
- Mechanism: SimHash LSH tables over keys (K = 8-10 bits, L = 75-220 tables); a key is sampled if it collides with
  the query in >= 2 tables; output is a self-normalised importance-sampling estimate. Sink and recent tokens exact.
  Hash codes on GPU, table lookup and attention on CPU. Decode only.
- Quality (Llama-3.1-8B): LongBench 71.2 -> 70.3 / 70.7; RULER 88.7 -> 86.4-87.6 at 2-7 % of full attention FLOPs.
  Supports our observation: top 20 % keys hold only 70-80 % of mass in some layers; top-k error 15-20 %.
- Applies to prefill: no. A chunk of 2,000 queries x 16 heads needs 32,000 table probes per layer per chunk on CPU,
  and a sampling estimator has standard error proportional to 1/sqrt(samples) on the value vectors, which for diffuse
  attention needs a sample count comparable to the key count to reach ~1 % error [I]. Reject for prefill.

### 3.5 Key clustering: Squeezed Attention [R], Multipole Attention [R], ClusterKV [A], PQCache [A]
- Squeezed Attention (arXiv 2411.09688, ACL 2025): offline k-means on the fixed context's keys (centroids = 5 % of
  tokens); a query scores centroids and loads only clusters above a threshold; the rest are dropped. LongBench
  34.69 -> 34.52 at 90 % sparsity on LLaMA-2-7B-32K, but 36.47 -> 35.25 at 80 % on Llama-3.1-8B (GQA hurts). Does not
  accelerate the context's own prefill; clustering is an offline cost.
- Multipole Attention (arXiv 2506.13059, NeurIPS 2025): same, but non-selected clusters contribute
  N_i exp(q.Kc_i) Vc_i (count-weighted centroid key and mean value), which is exactly the near/far mean-field form we
  already rejected. LongBench v1 on Llama-3.1-8B at ~11 % of memory ops: 47.0 -> 42.5 (dropping instead: 39.6).
  Authors state it "does not accelerate attention during the prefill phase"; prefill clustering adds 13-15 %.
- ClusterKV, PQCache: decode-time recall of evicted tokens; they add work to prefill.
- Applies to us: no. Decode-only, and the published accuracy of the centroid form (-4.5 points) agrees with our own
  rejection.

### 3.6 Low-rank attention scores: Loki [R], Eigen Attention [R], SALS [A]
- Loki (arXiv 2406.02542, NeurIPS 2024): keys have rank ~80 of 128 at 90 % variance; RoPE raises the rank; values are
  near full rank. Loki uses reduced-dimension scores only to RANK keys. Using them directly as logits ("PCAAttn",
  Appendix E) is a disaster: Llama2-7B perplexity 5.11 -> 38.40 at half dimension, 243 at quarter dimension.
- Eigen Attention (arXiv 2408.05646): folds SVD bases into W_Q/W_K/W_V/W_O (weight modification). Llama-3-8B
  perplexity 6.14 -> 6.72 at 0.8x, 8.51 at 0.6x without fine-tuning; with RoPE the extra un-projection made attention
  latency +8 % on Llama-3-70B.
- SALS (arXiv 2510.24273): confirms RoPE raises key rank; selects tokens in a RoPE-free latent space; decode.
- Applies to us: no. Cutting the QK^T dimension is not error-bounded in practice. Reject.

### 3.7 Dynamic sparse prefill attention: SampleAttention [R], MInference, FlexPrefill [A]
- SampleAttention (arXiv 2406.15486): samples query blocks, picks column/slash stripes to reach a cumulative-attention
  threshold; average sparsity 89.6 %, but one first-layer head keeps 73 % of keys; 1.13x-2.17x TTFT at 128K; claims
  > 99 % of full-attention score. FlexPrefill at gamma = 0.95 (numbers from POP's appendix): 1.13x at 32K with
  HotpotQA 57.83 -> 56.39.
- Applies to us: this is the family already rejected on real tensors (diffuse attention). The published gains at a
  safe threshold are small (1.13x). The only new angle is section 3.1: the criterion should be output contribution per
  layer, not attention mass.

### 3.8 HyperAttention [A]
- URL: https://arxiv.org/abs/2310.05869. LSH heavy entries + column sampling. ChatGLM2 at 32K: 50 % faster with
  perplexity 5.6 -> 6.3. As a baseline in SampleAttention: LongBench summarization score 109.69 -> 88.05. Reject.

---

## 4. Parallel / blocked context encoding

| Paper | Tag | Training-free | Quality evidence | Verdict for us |
|---|---|---|---|---|
| APE, arXiv 2502.05431 (ICLR 2025) | [R] | yes | Contexts never attend to each other; shared prefix + temperature + scaling. RAG LongBench: 42.86 vs sequential 42.24 (Llama-3.1-8B). Single long document split into < 7,500-token segments: GovReport 27.89 -> 29.10, MultiNews 23.63 -> 22.40, but the baseline is an 8K-context model that cannot read the document. Authors: "limitations in identifying relationships between contexts"; needs per-task tuning of temperature and scale | reject |
| CacheBlend, arXiv 2405.16444 | [R] | yes | Recompute ~15 % of tokens per layer chosen by KV deviation; F1 / ROUGE-L within 0.02 of full recompute on RAG sets (per-dataset numbers only in figures). Later papers (CacheClip, FusionRAG) report remaining gaps on RULER [A] | reject |
| Block-Attention, arXiv 2409.15355 | [A] | **no**, needs block fine-tuning | TTFT -98.7 % at 32K after fine-tuning | reject |
| TurboRAG, Parallel Context Windows | [M] | TurboRAG needs fine-tuning; PCW is training-free but degrades on tasks needing cross-window information | not re-read | reject |

Why none applies [I]: (a) the 24 GDN layers carry a sequential recurrent state through the whole book, so independently
encoded blocks cannot be merged at all for 75 % of the layers; (b) the workload is one coherent book, where
cross-block attention is the content, unlike independent RAG passages; (c) verbatim next-sentence requests need exact
positions. The attention-only analogue (GDN sequential, attention restricted to a block) is section 3.1 and must be
limited to selected layers.

---

## 5. Hybrid linear-attention / SSM + attention models

- **RidgeFill (1.1) is the only paper found that modifies inference of a pretrained GDN + attention hybrid and
  measures quality.** Its hybrid-specific findings: filled rows still update the GDN state, so their error is folded
  into the state every later token inherits; on Qwen3.5-9B the error sits in the values and the recurrent state, not
  in the keys (QK-norm leaves key scale little to correct); a "terminal-state correction" was needed only on
  Flash-Next. No per-layer breakdown of which late attention layers matter.
- Samba (arXiv 2406.07522, ICLR 2025) [R]: Mamba + sliding-window attention (window 2,048) trained that way;
  extrapolates to 256K passkey retrieval after 500 tuning steps; hybrids trained with FULL attention do not
  extrapolate (perplexity 13.66 vs 9.57 at 16K). Attention entropy is lowest in middle layers (precise retrieval) and
  higher in bottom and top layers. This is a trained property; it says nothing about windowing a model trained with
  full attention.
- Hybrid Architectures: Systematic Analysis (arXiv 2510.04800, Meta) [R]: 1:5 attention:Mamba is a good trade-off,
  attention blocks in the middle beat the front; does not test restricting attention windows inside hybrids.
- Retrieval-Aware Distillation for Transformer-SSM Hybrids (arXiv 2602.11374) [R]: 10 of 512 heads (2 %) of
  Llama-3.2-1B, clustered in upper-middle layers, recover 95 % of teacher performance on retrieval-heavy tasks once
  the rest is distilled into SSM heads. Trained, sub-3B, no long-context benchmark. Hint only: retrieval is carried by
  few heads, so a per-head (not per-layer) version of 3.1 is worth probing.
- ICL in SSM/hybrid models (arXiv 2510.23006) [A]: function vectors for in-context learning live in the attention
  layers of hybrids; models up to 77M parameters.
- **Plain statement:** there is no published training-free evidence that the attention layers of a full-attention
  hybrid can be windowed or subsampled because the recurrent layers carry long-range state. The idea is plausible and
  cheap to test, but it is ours to measure.

---

## 6. Exact algebraic tricks for a chunk of ~2,000 queries against a shared prefix

- **Nothing found.** No paper gives an exact (or 1/poly-accurate) sub-quadratic method that applies.
- Fast Attention Requires Bounded Entries (Alman, Song; arXiv 2302.13214, NeurIPS 2023) [A]: with entries bounded by
  B, attention can be approximated in n^(1+o(1)) time only if B = o(sqrt(log n)); at B = Theta(sqrt(log n)) truly
  sub-quadratic time is impossible under SETH. Our heads reach top-1 probability 0.08-0.34 over 1e5 keys, which needs
  a logit range above ln(1e5) ~ 11.5, far outside the bounded regime [I].
- What "shared far keys" buys exactly is batching, which Hydragen already covers: all queries of a chunk and all 4
  query heads of a KV group can be one GEMM against the same K and V, and the softmax can be merged across key
  segments with log-sum-exp. It changes kernel efficiency, not FLOPs [I].
- Rank arguments do not help: per head, Q K^T has rank <= 256, but the elementwise exp destroys it; reduced-rank
  logits fail empirically (3.6).

---

## Cost model for our system [I]

Inputs: at ~100k context the full-attention kernel is 59 % and GEMMs 40 % of prefill; 7 attention layers
(3,7,...,27) are active on non-final chunks because layer 31 is already skipped. Assume 75 % of a layer's GEMM cost
is skippable under fill (MLP, read-out, Q/O projections) and 25 % must stay (K/V projection, GDN state update).

| Change for book tokens | Attention saved | GEMM saved | Prefill time saved | Speedup |
|---|---|---|---|---|
| Identity fill, S=22 (layers 22-31) | 2/7 of 59 % = 16.9 % | 10/32 x 40 % x 0.75 = 9.4 % | ~26 % | ~1.36x |
| Identity fill, S=20 | 16.9 % | 11.3 % | ~28 % | ~1.39x |
| Identity fill, S=16 | 3/7 = 25.3 % | 15.0 % | ~40 % | ~1.67x |
| Identity fill, S=12 | 4/7 = 33.7 % | 18.8 % | ~52 % | ~2.1x |
| Streaming attention in one attention layer | ~8 % | 0 | ~8 % | ~1.09x each |
| Fill S=22 + streaming in layers 15 and 19 | 33.7 % | 9.4 % | ~43 % | ~1.75x |

These are ceilings. RidgeFill reached 85-92 % of its ceiling in vLLM and only ~75 % in llama.cpp. Because the
attention layers sit at 3,7,...,31, the split values that matter are just after an attention layer: S=20 and S=22
skip the same attention layers; S=16 adds layer 19; S=12 adds layer 15.

## Experiments, cheapest first

1. **Identity-fill emulation, no kernel work.** In any forward pass, save x_S for the book positions and overwrite
   the input of every layer l >= S at those positions with x_S (outputs at those positions are discarded). The final
   chunk and decode run normally. This reproduces POP-style fill exactly, including the GDN state update from x_S.
   Sweep S in {24, 22, 20, 16, 12} on 2-3 books x 6 requests; report ROUGE-Lsum ratio per request. Gate on the three
   next-sentence requests and the per-request 60 % floor, not on the average.
2. **Per-layer streaming-attention ablation.** For each attention layer in {27, 23, 19, 15, 11, 7, 3}, restrict the
   book-token chunks to keys in [first 64-128 tokens] + [previous 1-2 chunks]; final chunk unrestricted. One run per
   layer, then cumulative from the deepest. In a chunked prefill this is only a shorter key range.
3. **Offline pre-checks on the Q/K/V dumps (minutes, not decisive).** (a) Per head, the share of book-query attention
   mass that falls outside sink + 2-4k window: heads above ~95 % local mass can be windowed with a bounded per-layer
   error, independent of experiment 2. (b) If hidden states are dumped, build K/V of layers 23 and 27 from x_20 or
   x_22 and replay the FINAL-chunk queries: top-1 key agreement and output cosine for the next-sentence prompts.
   POP's 0.46 value cosine with intact task scores means a bad number here is not a rejection.
4. Only if S <= 16 is wanted: ridge map instead of identity (closed form, ~840k rows, under an hour), exact last
   2-4k book tokens, value rescale.

## Rejected after reading (one line each)

- SwiftKV, KV Prediction, YOCO, TokenGate, Block-Attention, TurboRAG: need training or weight changes.
- FastKV, SlimInfer, SPTS, GemFilter, LazyLLM, CutAttn: token selection depends on the question; cache cannot be
  shared by six questions; FastKV loses 14-20 % on GovReport.
- DASH: query-agnostic token halting, but -4.3 % LongBench-E / -12 % LooGLE at 1.7x.
- AdaSkip: -10 % GovReport ROUGE-L for 1.09x prefill.
- KVzip: query-agnostic, but adds a reconstruction pass; prefill gets slower.
- MagicPIG, Squeezed Attention, Multipole Attention, ClusterKV, PQCache: decode-only; add prefill work; the
  centroid form matches the mean-field approximation already rejected (-4.5 LongBench points published).
- Loki-style low-rank logits, Eigen Attention: direct low-rank attention raises perplexity 5.1 -> 38; RoPE raises key
  rank.
- SampleAttention, MInference, FlexPrefill, HyperAttention: mass-based dynamic sparsity; 1.13x at a safe threshold;
  already contradicted by our tensors.
- APE, CacheBlend, PCW: independent block encoding breaks the GDN state and cross-block content.
- SWA in all attention layers (SWAA): 73.0 -> 11.8 without training.
- RidgeFill with question-aware exact rows: best quality at deep splits, but the rows depend on the question.
