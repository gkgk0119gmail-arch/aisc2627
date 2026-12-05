# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning

arXiv 2307.08691 (Dao, 2023). The FA2 algorithm is what FlashInfer's sm80 prefill/append templates implement,
so these numbers bound what our A100 attention can reach.

## Problem
FlashAttention-1 is exact and O(N) memory but reaches only 25-40% of A100 matmul peak (fwd 30-50%, bwd 25-35%)
because of non-matmul FLOPs, too little parallelism for long sequences, and shared-memory traffic between warps.

## Key idea / mechanism
- **Fewer non-matmul FLOPs.** A100: 312 TFLOPS BF16 matmul vs 19.5 TFLOPS fp32 non-matmul (16x cost ratio).
  FA2 keeps the output un-normalized inside the KV loop and divides by the row sum once at the end; it stores
  only the logsumexp L = m + log(l) instead of (max, sum).
- **Parallelize over sequence length.** Forward: each (Q row block, head, batch) is an independent thread block,
  so a single long sequence fills the 108 SMs (FA1 parallelized only over batch x heads). Backward: one thread
  block per K/V column block, atomic adds for dQ.
- **Work partitioning inside a thread block.** Q is split across 4-8 warps, K/V shared; each warp owns its rows of
  QK^T and of the output, so no inter-warp shared-memory reduction (FA1 split K across warps -> "split-K" sync).
- **Forward algorithm.** Blocks Br x Bc from {64,128} x {64,128} (tuned per head dim; larger blocks spill registers).
  Outer loop over Q row blocks, inner loop over K/V column blocks with online softmax (running max m, sum l,
  unscaled O). Causal mask: blocks entirely above the diagonal are skipped (1.7-1.8x), only diagonal blocks masked.
- FLOP accounting used by the paper: attention fwd = 4 * N^2 * d * heads (halved for causal); end-to-end
  6 * N * params + 12 * layers * hidden * N^2 (training). Inference prefill = 1/3 of that: 2 * N * params + 4 * L * h * N^2 / 2.

## Results claimed
- A100 80GB SXM4, head dim 64/128, seq 512-16k with batch x seq = 16k: FA2 fwd up to **230 TFLOPS = 73% of peak**
  (bwd up to 63%); 1.7-3.0x vs FA1, 1.3-2.5x vs Triton FA, 3-10x vs PyTorch; ~2x vs xformers cutlass.
  Per-length values are only in figures; efficiency rises with seq length and with head dim 128 vs 64.
- End-to-end GPT-style training, 8xA100: up to 225 TFLOPS/GPU = 72% MFU (GPT3-2.7B at 8k context; baseline w/o FA 80).
- Same code on H100 without Hopper features: 335 TFLOPS. (Not relevant to us.)
- No numbers for head dim 256 (ours). Larger head dim = larger per-row register footprint, fewer rows per tile;
  FlashInfer/FA2 on sm80 are typically 10-25% less efficient at d=256 than at d=128, so assume ~150-190 TFLOPS.

## Applicability to AISC

### Prefill FLOP / time estimate for one 200k-token book on an A100 (312 TFLOPS BF16 dense)
Qwen3.5-9B: hidden 4096, 32 layers, SwiGLU intermediate 12288, 8 attention layers (16 q heads / 4 kv heads, d=256),
24 GDN layers, vocab 248320 (embed + lm_head = 2 x 1.0B params, not multiplied per prefill token).
- Dense (GEMM) part: MLP 3*4096*12288*32 = 4.8B + attention proj ~0.35B + GDN proj ~1.6B ~= 6.8B MACs/token
  -> ~13.6 GFLOP/token (the task's rule of thumb 2*9e9 = 18 GFLOP/token counts the embeddings too; use 14-18).
  200k tokens: 2.7-3.6e15 FLOP -> 8.7-11.5 s at peak, **~14-18 s at a realistic 200 TFLOPS**.
- Full attention (causal, 8 layers): 4*N^2*d*H/2 = 2*N^2*256*16 = 8192*N^2 per layer -> N=200k: 3.3e14 x 8 =
  **2.6e15 FLOP**, i.e. equal to the GEMM part. At ~150 TFLOPS: **~17 s**. (N=120k mean: 9.4e14 FLOP, ~6 s; N=71k: 2 s.)
- GDN layers: ~80 MFLOP/token (see gated-deltanet.md), 1.6e13 FLOP at 200k = 0.1 s of math; wall time a few %.
- Total ~30-35 s per 200k book -> 6-7k tok/s; 120k book ~15 s -> ~8k tok/s. Matches the 4-8k tok/s expectation.
  On the throttled 3090 (~25-40 TFLOPS effective) the same arithmetic gives ~1.5k tok/s, which is what we measure.
- Crossover: attention FLOPs = GEMM FLOPs at N ~ 14e9/8192 ~ 1.7e5 tokens. **Below ~100k tokens prefill is GEMM-bound,
  above ~170k attention dominates**; our books (71k-209k) straddle the crossover.

### What limits long-context prefill throughput
- Attention cost per chunk grows linearly with the number of already-cached tokens: with chunked prefill of
  T = 2048 tokens, chunk i costs 4*T*(i*T)*d*H per layer. Chunk 1: ~0 attention; chunk 100 (at 200k):
  4*2048*2e5*4096 = 6.7e12 FLOP per layer x 8 = 5.4e13 -> ~360 ms at 150 TFLOPS, on top of
  2048*13.6e9 = 2.8e13 FLOP ~ 140 ms of GEMM. So **step time rises from ~140 ms to ~500 ms across a 200k prefill**
  (mean ~310 ms; for a 120k book ~140 -> 350 ms). The last quarter of a 200k prefill is attention-bound, which is
  also why prefill tok/s measured on long books is lower than on short ones even though the GEMM cost is constant.
- Small chunks hurt GEMM efficiency (M=2048 rows is fine; M=512 would not be) and add per-step overhead (plan,
  scheduler, GDN chunk metadata, sampler). Larger chunks raise peak activation memory (we have ~0.35 GiB at 2048)
  and TPOT of co-scheduled decodes (each decode token waits for one chunk step).
- FA2/FlashInfer parallelize a single long sequence over SMs, so one request at a time already fills the A100;
  batching two books' prefills does not help compute, only overhead amortization.

(a) Already in vLLM/FlashInfer, flag only:
- Chunked prefill with causal block skipping and ragged batches is the default. Knobs: `--max-num-batched-tokens`
  (2048 now), `--max-num-seqs`, `--long-prefill-token-threshold` / `--max-num-partial-prefills` (how many prefills
  share a step), `--scheduler-delay-factor` is gone in V1; prefix caching for the sibling suffixes (99.8% hit).
(b) Custom kernel: none worth it. A d=256 sm80 tile retune in FlashInfer JIT is possible but the gain (<15% of the
  attention half) is not worth the risk this close to submission.
(c) Does not apply: backward pass, training MFU, H100 numbers.

## Concrete action items
1. Sweep `--max-num-batched-tokens` 2048 -> 4096 -> 8192 at TIME_SCALE=3. Expected: prefill +5-10% (fewer steps,
   better GEMM M; attention FLOPs unchanged), TPOT of overlapped decodes x2-4 (mean step ~310 -> 600-1200 ms). The TPOT SLO is 10x the single-run
   value (~600-1700 ms), so 4096 is likely safe, 8192 marginal. Check peak activation (0.35 GiB at 2048, ~linear).
   Cost: 3 runs. Must keep chunk >= the 1088-token hybrid block (v2_cap512 regression).
2. Record per-step prefill time vs position from server logs to confirm the 140 -> ~500 ms slope on the A100; if the
   last chunks are much slower than ~3.5x the first, attention is underperforming (bad d=256 tile) and worth a look.
3. Prefer scheduling one book's 6 siblings back-to-back (prefix hit) over interleaving books: the sibling prefill is
   ~1.4k tokens (<=1088 unaligned tail + 320 suffix) ~ 0.3 s vs 15-30 s for a cold book. Already the default order
   of arrival; do not reorder away from it.

## Rule / risk check
- Only scheduler/engine flags; no weight or model change. Larger chunks raise peak memory under the 24 GiB cap:
  re-run the startup memory table for each chunk size.
- Risk: TPOT regression for short-output (128-token) requests whose entire decode overlaps another book's prefill.
