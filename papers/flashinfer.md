# FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving

arXiv 2501.01005 (Ye et al., MLSys 2025). Companion blog: flashinfer.ai "Cascade Inference" (2024-02-02).
Installed in our image: flashinfer 0.7.3 (vLLM 0.34.0 FlashInfer backend = the kernels this paper describes).

## Problem
Serving workloads have heterogeneous KV layouts (paged, radix tree, shared prefix), uneven sequence lengths and
many attention variants; a single hand-written kernel is either slow (padding, idle SMs) or inflexible.

## Key idea / mechanism
- **Block-sparse row (BSR) KV format.** Attention over any KV layout is expressed as a sparse Q x KV mask with
  block rows Br (query tile) and block columns Bc (page size). Paged KV = BSR with Bc = page; radix/tree sharing
  and masks are the same format. Ragged (unpadded) queries use indptr arrays; no data is copied, only index
  arrays are built. Overhead of sparse vs dense KV: <1% in decode, ~10% in prefill (App. B).
- **Composable formats = multi-level cascade attention.** The KV of a batch is split into several BSR matrices:
  a shared prefix stored once with a large Br (one block row covers all requests x all query heads, so the prefix
  KV tile is loaded into SMEM once and reused by every query), and per-request suffixes with Br = 1. Each part is
  computed with a prefill-style (multi-query) kernel and produces an *attention state* (partial output V, LSE s).
  States are merged with the associative operator (V1,s1) + (V2,s2) = (V1 e^{s1}+V2 e^{s2})/(e^{s1}+e^{s2}),
  s = log(e^{s1}+e^{s2}) -- exact, same trick as FlashAttention's online softmax. API: `MultiLevelCascadeAttentionWrapper`,
  `BatchDecodeWithSharedPrefixPagedKVCacheWrapper`, `merge_state(s)` (all present in flashinfer 0.7.3 `cascade.py`).
  Why it is faster: decode kernels can only stream KV through L2/HBM (one query row per KV read); the prefix handled
  by a multi-query kernel reads the prefix KV from HBM once per step instead of once per request, and uses tensor cores.
- **JIT-specialized kernels.** CUDA/CUTLASS templates with user functors (QueryTransform, KeyTransform, LogitsTransform,
  LogitsMask, OutputTransform) compiled per variant (soft-cap, sliding window, custom masks, fused RoPE). FA2-style
  templates for sm75-sm89 (A100 = sm80 uses Ampere LDGSTS async copies), FA3-style for sm90.
- **Load-balanced plan/run scheduling.** Each step a CPU "plan" computes, for all requests, cost = a*l_q + b*l_kv,
  splits long KV into chunks of at most L_kv = total_work / #CTAs (split-KV) and greedily assigns chunks to CTAs
  (longest first, priority queue). Partial results are reduced in a deterministic order (no atomics). The "run"
  stage is a persistent kernel with a fixed grid, so it is CUDA-graph compatible; the plan is reused across layers.
  Tile selection: query tile = smallest of {1,16,32,64,128} covering the average query length with GQA heads folded
  into the query dimension (our GQA group 16/4 = 4 -> decode uses a 16-row tensor-core tile).
- **FP8 KV (App. F).** Q/O stay fp16/bf16, KV stored fp8 e4m3 and dequantized in-kernel with a fragment shuffler
  (Gupta 2024); claimed lower memory and higher bandwidth utilization "without significantly compromising accuracy".

## Results claimed
- Kernel study (H100): shared-prefix composable vs single BSR, suffix 128 tokens (App. G.2, latency in us):
  prefix 1k: 45 vs 47 (bs16), 88 vs 130 (bs64); prefix 8k: 89 vs 227 (bs16), 126 vs 932 (bs64);
  prefix 32k: 217 vs 946 (bs16, 4.3x), 255 vs ~4090 (bs64, ~16x). Blog: up to 31x over vLLM 0.2.6 PagedAttention and
  26x over non-cascade FlashInfer decode for a 32k shared prefix, batch >= 128, unique suffix <= 256 (H100; A100 also tested).
  Gain grows with prefix length and batch size, shrinks with suffix length.
- Serving: 29-69% inter-token latency reduction vs Triton backend in SGLang (Llama 3.1 8B/70B, H100);
  load balancing: TTFT 411 vs 422 ms (no balancing) vs 566 ms (Triton), ITL 8.6 vs 13.9 vs 11.1 ms for U(4k,16k) inputs.
- Long context (StreamingLLM): 28-30% latency reduction from fused RoPE+attention. Parallel generation n=4: ITL -14/-17%.
- vLLM integration with fp8 e4m3 KV: median ITL 10.9 vs 12.6 ms (-13%). Prefill at 16k on H100: 612 TFLOPS (FA3 path).
- Hardware: A100 40GB SXM and H100 80GB. No A100 numbers for FP8 or cascade are given in the paper.

## Applicability to AISC
Setting: one A100 (sm80), 24 GiB cap, 6 sibling requests per book sharing a 99.8% prefix (71k-209k tokens),
unique suffix 220-320 tokens, outputs 128 or 1200 tokens, Poisson arrivals, prefill-dominated.

Decode-step traffic math (A100, ~1.5-2 TB/s): weights ~15 GiB per step. Prefix KV per request at 200k = 6.4 GiB BF16
/ 3.2 GiB FP8. Six siblings decoding together without cascade read 6 x 3.2 = 19 GiB of KV per step (~10-12 ms),
i.e. more than the weight read; with cascade the prefix is read once (3.2 GiB, ~2 ms). So cascade can cut a
*pure-decode* step from ~22 ms to ~12 ms when all 6 siblings are in the batch -- but:
- siblings arrive Poisson-spread, and prefill is serialized (~15-30 s per book on A100), so the number of
  siblings decoding concurrently is often 1-3, not 6;
- a decode step that also carries a 2048-token prefill chunk costs ~150-500 ms (see flashattention2.md); 10 ms of
  redundant KV reads is <7% of such a step. The gain is concentrated in prefill-free windows (end of the trace,
  1200-token outputs), where it improves TPOT, not req/s (req/s ceiling is arrival-bound, ~0.108).
Conclusion: cascade helps our 6-sibling case in principle (prefix 200k >> the 32k where the paper sees 4-16x on the
attention kernel alone), but end-to-end it is a TPOT-tail optimization worth maybe 10-30% of decode time.

(a) Already in vLLM 0.34 / FlashInfer, flag only:
- FlashInfer backend with `--kv-cache-dtype fp8` (we use it; backend lists fp8/fp8_e4m3; on sm80 it is the FA2 JIT
  path with in-kernel dequant, trtllm-gen paths are Hopper/Blackwell only). Plan/run load balancing and split-KV
  for mixed batches (one 2048-token chunk + a few 1-token decodes over 200k KV) are automatic.
- Prefix caching of the shared book pages (KV reuse, memory). Note vLLM 0.34 `disable_cascade_attn` says
  "cascade attention has been removed, so this has no effect": the old V1 FlashAttention cascade path is gone.
(b) Needs custom code (allowed, costly):
- Cascade attention for sibling decodes: a vLLM attention-backend plugin that, in `build()`, detects requests whose
  block tables share a prefix (same book) and plans a 2-level `MultiLevelCascadeAttentionWrapper` (level 0 = shared
  pages, level 1 = per-request suffix pages) instead of the single paged wrapper. No CUDA needed (kernels exist),
  but: CUDA-graph capture (plan shapes change per step; may need to run those steps eagerly or piecewise),
  FP8 KV + cascade on sm80 untested, hybrid-model block size 1088 alignment, and mixed prefill/decode batches.
  Estimated effort 2-4 days; gain: pure-decode step -30..-50% with >=3 siblings, overall TPOT -10..-30%.
(c) Does not apply: FA3/Hopper kernels, TMA, trtllm-gen; the 70B/4xH100 multi-GPU results; sliding-window variants.

## Concrete action items
1. Keep FlashInfer + FP8 KV (done). Verify on the A100 that fp8 e4m3 KV picks the FA2 JIT path and that the first
   JIT compile happens at startup (warm-up), not on the first real request (TTFT risk). Cost: 0.
2. Measure how often >= 2 siblings decode in the same step without a prefill chunk (parse server.log). If < 20% of
   decode steps, drop cascade. Cost: 1 h.
3. Only if (2) is high: prototype the 2-level cascade backend behind `AISC_CASCADE=1`, eager mode first;
   compare TPOT p50/max on the TIME_SCALE=3 trace. Cost: 2-4 days, gain TPOT -10..-30%, req/s ~0.

## Rule / risk check
- No model/weight change, no draft model, no response cache: cascade is exact attention, allowed ("custom kernel").
- FP8 KV is an inference-engine setting, not weight quantization; accuracy ratio 0.993-1.003 vs BF16 locally.
- Risk: cascade + CUDA graphs + FP8 + 1088-token hybrid blocks is an untested combination on sm80; any numerical
  change in the merge order is tiny (fp32 LSE merge) but should be re-checked against the 60% per-request rule.
