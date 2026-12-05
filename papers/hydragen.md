# Hydragen: High-Throughput LLM Inference with Shared Prefixes

arXiv 2402.05099 (Juravsky, Brown, Ehrlich, Fu, Re, Mirhoseini; 2024).

## Problem
When many sequences share a long prefix (few-shot prompt, document, sampling n candidates), PagedAttention/radix
caching deduplicate the prefix KV in memory but every sequence still re-reads it from HBM at each decode step with a
matrix-vector product; attention becomes the decode bottleneck as batch x prefix grows.

## Key idea / mechanism
- **Attention decomposition (exact).** Split K = K1 || K2, V = V1 || V2 (prefix, suffix). Compute SDP(Q,K1,V1) and
  SDP(Q,K2,V2) separately, each with its log-sum-exp LSE(Q,K) = log sum exp(QK^T/sqrt d); recombine
  SDP(Q,K,V) = (SDP1 e^{LSE1} + SDP2 e^{LSE2}) / (e^{LSE1} + e^{LSE2})  (Eq. 5; subtract max LSE for stability).
  This is the FlashAttention blocked-softmax identity applied across sequences; identical to FlashInfer's merge_state.
- **Inter-sequence batching.** Because the prefix K1/V1 is identical for all b sequences, stack their queries:
  q.view(1, b*nq, heads, d) and run ONE attention call over the prefix. During decode (nq = 1) this turns b
  matrix-vector products (each streaming the whole prefix KV from HBM) into one matrix-matrix product with b*heads
  query rows: prefix KV read once per step, tensor cores used, arithmetic intensity x b. Suffix attention stays
  per-sequence (memory-bound FlashAttention/Triton). Hierarchical sharing = apply the same split at every node of
  the prefix tree and batch per level.
- **Implementation.** Pure PyTorch + flash-attn 2.3.6 for the prefix + an xformers Triton kernel for ragged suffixes
  (CUDA-graph friendly); no custom CUDA. Requires the attention primitive to return LSE.
- **When it helps (Sec. 3.4).** Only when attention is a major part of decode time: large batch, long shared prefix,
  short unique suffixes, and multi-head rather than GQA/MQA (smaller KV -> smaller share). At small batch, decode is
  bound by reading model weights and Hydragen gives ~nothing.

## Results claimed
- End-to-end decode throughput (CodeLlama-13B, 8xA100-40GB TP, 128 output tokens, k tok/s, Table 3):
  batch 32: Hydragen 2.0 (1k prefix) / 1.8 (16k), vLLM 1.6 / 0.3, no-attention ceiling 2.3.
  batch 256: Hydragen 9.6 / 8.8, vLLM 6.1 / 0.4, ceiling 11.4. batch 1024: Hydragen 15.6 / 14.0, vLLM 4.2 / 0.4,
  ceiling 18.5. "Up to 32x over the best baseline" at batch 1024, prefix 16k; vLLM falls from ~5k to <500 tok/s as
  the prefix grows 1k -> 16k while Hydragen loses <15%. Hydragen stays within 50-70% of the no-attention ceiling.
  Smallest batch reported is 32; at batch 32 the gain is 1.25x (1k prefix) to 6x (16k prefix) over vLLM.
- Attention microbenchmark (1 A100-40GB, 8 q heads / 1 kv head, d=128, Fig. 4): speedup over FlashAttention
  ~6x (bs 512, prefix 1k), ~10x (bs 1024, 2k), ~12x (bs 2048, 4k), ~16x (bs 4096, 8k) at suffix 0, decaying to
  ~2x / 3.5x / 5x / 8x at suffix 512. H100 similar; L40S up to 35x (higher FLOP:bandwidth ratio).
- Long-document QA (Yi-6B-200k, 19.9k-token shared document, 4xA100): Hydragen answers 256 questions faster than
  FlashAttention answers 64; FlashAttention OOMs at >= 128; Hydragen within 60% of the no-attention bound.
- Hierarchical (APPS, CodeLlama-7B, 128 samples/problem): two-level sharing -18% time at equal batch, -55% with the
  memory freed to enlarge the batch.

## Applicability to AISC
Our case: b = 6 siblings per book, prefix 71k-209k (far longer than any in the paper), suffix 220-320 prompt tokens
+ 128 or 1200 generated tokens, GQA 16/4 with d = 256, 8 attention layers only, one A100.
- Per decode step with all 6 siblings active at 200k: prefix KV read 6 x 3.2 GiB (FP8) = 19 GiB vs weights 15 GiB.
  Hydragen-style batching reads 3.2 GiB once: step ~(15+19)/1.5 TB/s = 23 ms -> ~12 ms, i.e. ~1.9x on a pure-decode
  step -- the paper's "batch 32, 16k prefix" regime is roughly b x prefix = 512k token-reads; ours is 6 x 200k = 1.2M,
  so the attention share is similar even though b is tiny. GQA already folds 4 q-heads per kv-head into a 16-row
  tensor-core tile (FlashInfer decode); Hydragen would make it 24 rows (6 x 4): still a thin GEMM, but the win is the
  single KV read, not the tensor cores.
- But the paper's assumption "all b sequences decode in lockstep" is the weak point for us: Poisson arrivals and
  serialized 15-30 s book prefills mean siblings overlap partially (often 1-3 concurrent), and any step that also runs
  a 2048-token prefill chunk is dominated by that chunk (~150-500 ms), making the 10 ms KV saving <7%. Expected end-to-end:
  TPOT -10..-30% in prefill-free windows (notably the 1200-token outputs), req/s unchanged (arrival-bound).
- Growing suffix hurts Hydragen (Fig. 4); for us suffix is at most 320 + 1200 tokens << 200k prefix, so negligible.
- Is anything similar available today? FlashInfer 0.7.3 (in our image) ships exactly this as cascade attention:
  `MultiLevelCascadeAttentionWrapper`, `BatchDecodeWithSharedPrefixPagedKVCacheWrapper`, `merge_state(s)`
  (see flashinfer.md; FlashInfer's prefix kernel also tiles the prefix KV in shared memory). vLLM had a cascade path
  in the V1 FlashAttention backend (2025) but vLLM 0.34's `disable_cascade_attn` doc says it "has been removed";
  the FlashInfer backend in 0.34 uses a single paged wrapper. SGLang's RadixAttention deduplicates storage only
  (the paper's point) -- no batched prefix compute there either.

(a) Already in vLLM/FlashInfer, flag only: nothing end-to-end. Prefix caching (storage dedup, 99.8% hit) is on.
(b) Custom code (allowed): a vLLM attention-backend plugin implementing the 2-level cascade with FlashInfer's
  wrappers for decode-only batches whose block tables share a prefix (same book). Hydragen's own code is a
  reference for the LSE merge and the suffix handling; no CUDA kernel is needed. Effort 2-4 days, main risks:
  CUDA-graph capture (fall back to eager/piecewise for cascade steps), FP8 KV + sm80 + hybrid 1088-token blocks,
  mixed prefill+decode steps (use the plain path there). Gain: pure-decode steps -30..-50% with >= 3 siblings.
(c) Does not apply: batch 256-4096 sampling regimes, multi-GPU TP, tree-structured few-shot sharing (our tree has one
  level: book -> 6 prompts), the 8-way multi-head models; prefill is not addressed by Hydragen at all.

## Concrete action items
1. Instrument the server log: per decode step, number of running siblings of the same book and whether a prefill
   chunk is in the step. Decide on cascade only if >= 2 siblings co-decode in > 20% of prefill-free steps. Cost: 1 h.
2. If yes: prototype `AISC_CASCADE=1` backend (FlashInfer cascade wrappers, eager mode) and measure TPOT p50/max and
   accuracy on the TIME_SCALE=3 trace. Expected TPOT -10..-30% in decode-only windows; req/s ~0. Cost 2-4 days.
3. Cheaper alternative with most of the benefit: keep sibling decodes aligned (do not preempt siblings, cap
   `--max-num-seqs` so a book's 6 run together) so the L2 cache (40 MiB on A100) at least partly serves repeated
   prefix-page reads within a step -- only helps for small prefixes, so expect little; measure before relying on it.

## Rule / risk check
- Exact attention, no model change, no response cache, no draft model: allowed as a custom kernel/backend.
- Numerical: the LSE merge is computed in fp32; FP8 KV dequant order unchanged; re-verify per-request >= 60% accuracy.
- Risk/benefit: this is the most expensive item on the list for the smallest req/s effect; only TPOT tail improves.
