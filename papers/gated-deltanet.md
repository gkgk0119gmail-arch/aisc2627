# Gated Delta Networks: Improving Mamba2 with Delta Rule

arXiv 2412.06464 (Yang, Kautz, Hatamizadeh; ICLR 2025). Qwen3.5-9B's 24 linear-attention layers are Gated DeltaNet
(HF config: linear_num_key_heads 16, linear_num_value_heads 32, key/value head dim 128, conv kernel 4).

## Problem
Mamba2's scalar gate forgets everything uniformly (bad in-context recall); DeltaNet's delta rule recalls precisely
but cannot clear its state. Combine both without losing the hardware-efficient chunkwise training algorithm.

## Key idea / mechanism
- **Recurrence (Eq. 10).** S_t = S_{t-1} (alpha_t (I - beta_t k_t k_t^T)) + beta_t v_t k_t^T, o_t = S_t q_t.
  S is a d_v x d_k matrix per head (128 x 128 here). alpha_t in (0,1) is a Mamba2-style data-dependent decay
  (exp(-softplus(x W + b) * A) in the released code), beta_t = sigmoid(linear(x)) is the write strength.
  alpha -> 1 gives DeltaNet (online gradient step on ||S k - v||^2 with lr beta), alpha -> 0 wipes the state.
  Mamba2 is the special case beta = 0 (no erase). The update is a rank-1 generalized Householder transition.
- **Layer block.** q, k, v = linear -> short causal conv (kernel 4) -> SiLU; q, k L2-normalized; alpha, beta linear;
  output = RMSNorm(o) * SiLU(gate) -> out proj. SwiGLU MLP after, as in Llama. Hybrids H1 (GDN + sliding-window
  attention) and H2 (Mamba2 + GDN + SWA) add attention every few layers; Qwen3.5 is this pattern (3 GDN : 1 full attn).
- **Chunkwise parallel algorithm (Sec. 3.3, chunk size C; FLA/vLLM use C = 64).** Split the sequence into chunks.
  Within a chunk the product of Householder matrices is expanded with the WY representation and the UT transform:
  T = [I + strictLower(diag(beta) (Gamma o K K^T))]^{-1} diag(beta)  (C x C lower-triangular solve, Gamma = decay mask),
  W = T K, U = T V. Then per chunk, with gamma = cumulative alpha inside the chunk:
  S_[t+1] = gamma^C S_[t] + (U - W S_[t]^T)^T K->   (inter-chunk: two d x d x C matmuls)
  O_[t] = Q<- S_[t]^T + (Q K^T o M) (U - W S_[t]^T)  (intra-chunk: C x C x d matmuls)
  Everything is matmul-shaped (tensor cores); the C x C inverse is done by forward substitution. Cost per chunk per
  head ~ O(C^2 d + C d^2) -> per token ~ 2(2Cd + 2d^2) ~ 100 kFLOP (d=128, C=64); x32 heads x24 layers ~ 80 MFLOP/token,
  vs ~14 GFLOP/token for the dense GEMMs: <1% of prefill FLOPs, linear in N (no N^2 term).
- **Decode.** One token = the recurrence itself: read S (2 MiB fp32 per layer x 24 = 48 MiB), rank-1 update, write
  back. Memory-bound, independent of context length. vLLM: `VLLM_GDN_DECODE_KERNEL` cuda|triton.
- **State size.** Per sequence 24 layers x 32 heads x 128 x 128 x 4 B = 48 MiB fp32 + conv state (4 x 2048-6144 ch).

## Results claimed
- 1.3B models, 100B FineWeb-Edu tokens: Wiki ppl 16.42 (Mamba2 16.56, DeltaNet 17.71), zero-shot avg 55.32 (54.89 /
  52.14); H1 56.40, H2 56.18. S-NIAH-2 at 4k: GDN 92.2 vs Mamba2 56.2 vs DeltaNet 18.6; S-NIAH-3 at 2k: 84.2 vs 47.6 / 47.0.
- LongBench avg: GDN 16.6, Mamba2 13.5, Transformer++ 11.0, H2 18.4. Length extrapolation to 20k: lowest ppl among RNNs.
- Training throughput (Fig. 3, 1 H100, 2k x 16 .. 16k x 2): GDN ~= DeltaNet, "2-3K tok/s" slower than Mamba2;
  Transformer++ (FA2) fastest only at 2k; hybrids keep throughput flat as length grows while attention falls.
- Head dim ablation (400M, avg ppl / acc): 64 -> 28.31 / 46.35, 128 -> 27.35 / 47.26, 256 -> 27.13 / 47.38
  (128 chosen as the trade-off; Qwen3.5 uses 128).

## Applicability to AISC
Why it matters for us: the recurrent state is the *only* thing a GDN layer carries forward, and it is a
non-invertible function of the entire prefix.
- **The state cannot be partially cached.** S_t depends on every earlier token through data-dependent decays and
  Householder erases; there is no way to (i) derive S_t from a later S_{t'} (no inverse), (ii) skip ahead from an
  earlier checkpoint without re-running every token in between, or (iii) store "pages" of state like KV blocks.
  Reuse therefore requires an exact-prefix checkpoint at an exact position; beyond it, the remaining tokens are
  recomputed with the chunkwise kernel (cheap: ~80 MFLOP/token).
- **Prefix reuse for the 6 siblings.** vLLM 0.34 hybrid prefix caching = `mamba_cache_mode = "align"`: it stores the
  GDN state only at block-aligned positions (i x block_size, our block = 1088 tokens with FP8 KV) and at the end of
  each prefill; a sibling that matches the book prefix resumes from the last aligned checkpoint <= match length and
  recomputes <= 1087 tail tokens + its 220-320 suffix tokens (~1.4k tokens, ~0.3 s on an A100) instead of the full
  120k-token prefill. This is why we see an ~83% prefix hit rate and why sibling TTFT is small. One checkpoint costs
  ~50 MiB, so checkpoints are sparse by design; the "align" block table frees interior states.
- **Prefill cost.** Linear layers are ~1% of FLOPs and a few % of wall time at any length; at 200k, prefill time is
  ~50% dense GEMM + ~50% full attention (8 layers, see flashattention2.md). Nothing to gain by optimizing GDN prefill.
- **Decode cost.** 48 MiB state read+write per token per sequence (~0.1 ms) vs 15 GiB weights (~10 ms) and up to
  3.2 GiB FP8 KV per 200k request: GDN decode is free; the 8 attention layers' KV reads are what grow with batch.
- **Memory.** 48 MiB x (running + cached) states is small next to the 5.5 GiB KV pool; 6 running siblings = 0.3 GiB.

(a) Already in vLLM 0.34, flag only: align-mode prefix caching (automatic with `--enable-prefix-caching`),
  `--mamba-block-size` (must stay aligned with the attention block), `--mamba-ssm-cache-dtype` (float32 default; bf16
  halves checkpoint size but risks accuracy drift over 200k steps -- the paper trains with fp32 state), decode kernel
  choice via `VLLM_GDN_DECODE_KERNEL`.
(b) Custom code: an explicit "checkpoint at the shared-prefix junction" so the sibling tail recompute is ~320 tokens
  instead of ~1.4k (`enable_mamba_shared_prefix_checkpoint` exists but only for EAGLE/MTP); gain ~0.25 s per sibling,
  5 x 10 books = ~12 s total -> not worth it. Host-RAM offload of GDN checkpoints + attention KV so a book evicted by
  the next book can return without a 15-30 s re-prefill (512 GiB host RAM): the state is only 48 MiB, the KV 3-6 GiB;
  vLLM's CPU offload connector handles attention KV blocks, mamba states would need the plugin. Only valuable if books
  are revisited after eviction -- in our trace siblings arrive close together and the pool holds two books, so rarely.
(c) Does not apply: training throughput, SWA hybrids, model-quality numbers (we cannot change the model).

## Concrete action items
1. Keep prefix caching in align mode; confirm on the A100 log that sibling requests report ~99% cached tokens
   and that `num_cached_tokens` is a multiple of 1088. Cost: 0.
2. Keep `mamba_ssm_cache_dtype` = float32 (accuracy over 200k steps); do not trade it for KV space.
3. Verify the GDN prefill path is the Triton/CuTe chunk kernel (C = 64) and not the per-token recurrent fallback for
   partial first chunks: a 2048-token chunk must take ~ms, not ~100 ms, in the GDN layers. Profile one step.
4. Scheduling consequence: never evict a book whose siblings are still expected (the 6 arrive within minutes);
   with a 349k-token pool, two books fit, so prefer arrival order and avoid preemption (`--max-num-seqs` small).

## Rule / risk check
- No model change; state dtype and caching are engine settings. Checkpoint reuse is exact (same kernel, same
  positions), so no accuracy effect. Risk: if the match length is not block-aligned the tail recompute is silent but
  correct; a mismatch bug would show as garbage output -- the 0.993-1.008 accuracy ratios say it is fine.
