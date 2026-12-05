# Marconi: Prefix Caching for the Era of Hybrid LLMs (arXiv 2411.19379, Pan et al., 2024)

## Problem
Prefix caching for hybrid (SSM/linear-attention + attention) models. SSM states are updated in place, so a state at the end of a
sequence cannot be "rolled back" to represent a prefix: reuse is all-or-nothing and needs an exact state checkpoint at the
hit position in every SSM layer. Per-block checkpointing (vLLM style) stores one full SSM state per block (10–100× a token's
KV), and almost none of them are ever reused (block 32: 25.0% of KV blocks reused vs 0.4% of SSM states, a 65.3× gap).

## Key idea / mechanism
- **One radix tree for KV + SSM state.** Edges hold the KVs of their tokens plus the SSM states "for all tokens before the
  edge's last token". Nodes with >1 child are *purely-input* shared prefixes (system prompt, few-shot, our book text);
  nodes with ≤1 child are *input+output* prefixes (chat history).
- **Admission = speculative insertion.** Before prefilling, insert the request's tokens into the tree *without* allocating.
  If the insertion would create a new intermediate node (a branch point), checkpoint the SSM state at exactly that token
  during prefill. Additionally, always checkpoint the SSM state at the **last decoded token** (chat resumes from there).
  At most ~2 SSM checkpoints per sequence; everything else is rejected. Consequence: a purely-input prefix is *identified*
  by its 2nd occurrence and only *hits* from the 3rd occurrence onward. KVs are still cached for the whole sequence.
- Chunked-scan SSMs (Mamba-2 style): cache the state at the second-to-last chunk boundary. Non-chunked (Mamba-1/Jamba):
  two-pass prefill (prefix first to obtain the state, then the rest).
- **FLOP-aware eviction.** Utility `S(n) = recency(n) + α · flop_efficiency(n)`, with
  `flop_efficiency = (total FLOPs saved across layers) / (memory of all cached states)`, both terms normalised to (0,1)
  over all nodes; a child's savings are computed relative to its parent. Table 1 (7B hybrid): FLOPs-saved-per-byte ≈ `L+8192`
  for attention vs `200L` for SSM (L = prefix length) → long SSM-backed prefixes are worth far more per byte than short ones.
  Evict the lowest-utility node among nodes with ≤1 child (not only leaves); evicting an intermediate node frees its SSM
  state and its KVs are absorbed by the child. On a hit only the hit node's timestamp is refreshed.
- **α tuning:** α=0 (pure LRU) until the first eviction, then after a bootstrap window of 5–15× the requests seen so far,
  a parallel grid search over α replays the recorded requests and keeps the best hit rate ("a few seconds").

## Results claimed
7B hybrid {4 attn, 24 SSM, 28 MLP} and Jamba-1.5-Mini on A100-40GB; LMSys / ShareGPT / SWE-Bench agent traces.
Token hit rate vs vLLM+ (block-32 checkpointing): 4.5× / 7.3× / 34.4×. vs SGLang+ (same admission, LRU eviction):
+19.0–219.7% (SWE-Bench 16.4% → 32.7%). P95 TTFT reduction up to 36.9% / 73.2% / 46.8% (281 / 106 / 617 ms) vs vanilla.
Gains grow with sequence length (SWE-Bench) and with cache contention (60 GB vs 140 GB sweep).

## What vLLM v0.34.0 already does (checked in the `aisc2627:cand1` image)
- `mamba_cache_mode="align"` (automatic with prefix caching): Mamba state is written at every scheduler step and at every
  `i·block_size` position (block = 1088 tok with FP8 KV); earlier per-step states are retired as prefill advances.
- `--prefix-cache-retention-interval` (default **0**): `MambaManager.reachable_block_mask` keeps only "reachable
  boundaries" — the replay boundary (prompt tail, `num_prompt-1` floored to 1088) and a detected
  `shared_prefix_boundary` ("Marconi-style APC" in the docstring). `None` = dense (every block), `k·1088` = periodic.
- Junction detection (`KVCacheManager.get_computed_blocks`): when the attention group hits further than the Mamba group,
  the boundary `num_new_computed + num_uncached` is pinned so the *next* request computing through it retains a Mamba state
  there. This is exactly Marconi's "2nd occurrence identifies, 3rd hits" behaviour — no speculative insertion exists.
- Eviction: plain LRU over blocks (`FreeKVCacheBlockQueue`), freed tail-first; no FLOP/utility term.
- `--enable-mamba-shared-prefix-checkpoint` is EAGLE/MTP-only; not applicable.

## Applicability to AISC
- Our sharing pattern is Marconi's "purely input" prefix: 6 siblings, 99.8% shared book, unique suffix ~220–320 tok.
  Sibling 1 retains one Mamba checkpoint at `P1 = floor((len1-1)/1088)·1088`. Sibling 2 can reuse it only if the
  divergence point `D = len1 - suffix1` is ≥ P1. Since the suffix (~300) is shorter than the block (1088), roughly
  ~70% of books hit on the 2nd sibling; in the other ~30% sibling 2 gets a **Mamba miss → full re-prefill of the book**
  (attention hit is useless because the hybrid hit is the minimum over groups), which then pins the junction so
  siblings 3–6 hit. One extra 70–200k-token prefill per such book ≈ 15–60 s of GPU time, during which TPOT of all
  co-running decoders is inflated. This should be verified in `server.log` (sibling 2 with `num_cached_tokens`≈0).
- Marconi's FLOP-aware eviction matters little here: all cached objects are the same kind (long book prefixes) and the
  only question is *which book* to keep; LRU + "don't evict a book whose siblings are still expected" is the right rule.
- Scheduling question (book N arrives while book N-1 summaries decode, KV = ~2 books):
  1. Never evict/preempt a book whose siblings are running or still expected (<~90 s since its first arrival).
     vLLM cannot evict blocks referenced by running requests; blocks of *waiting* siblings are unprotected, which is
     what `--cache-aware-admission-window` fixes (admits the cached-prefix sibling before a cold request can evict it).
  2. Admit waiting requests whose prefix is fully cached first (siblings 2–6: ~300 unique tokens + ≤1088 recompute).
  3. Start book N's cold prefill immediately (it is the critical path for total time) but keep it from preempting N-1's
     decoders: `scheduler_reserve_full_isl=True` (default) already refuses admission unless the full prompt fits.
  4. Among cached siblings, short requests (`max_tokens` 128: next/blank) before long summaries.
  5. SSM-specific: make sure sibling 1 leaves a reusable Mamba state at the junction (see action 1 below).

## Concrete action items
1. **Pin a Mamba checkpoint near the book end for cold requests** (Marconi speculative insertion, specialised to our
   workload): in a `--scheduler-cls` subclass (or an `aisc_patches` hook on `KVCacheManager.get_computed_blocks`), for a
   request with 0 cached tokens set `request.shared_prefix_boundary = floor((prompt_len - 512)/1088)·1088`. Cost: one
   extra Mamba state (24 layers ≈ 50 MB ≈ 3 attention blocks) per book. Gain: removes the ~30%-probability full
   re-prefill of sibling 2 (15–60 s GPU each; ~3 books per run). Lowest-risk, highest-value item in this note.
2. Alternative without code: `--prefix-cache-retention-interval 10880` (every 10 blocks) — but ~19 checkpoints × 50 MB ≈
   1 GB of a 5.5 GiB pool for a 200k book, and it still does not target the tail. Not recommended; dense (`None`) is
   impossible (~184 × 50 MB per book).
3. `--cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0` (fcfs only): cached-prefix siblings jump the
   queue; protects book N-1 blocks when a backlog exists. Cost: ≤16 hash lookups per step.
4. Check `--max-num-batched-tokens` is a multiple of 1088 (2176 or 3264 instead of 2048): with align mode the scheduler
   needs budget for a whole 1088-token chunk ("Insufficient budget for a block-aligned chunk"), so 2048 may be acting
   as 1088/step. Measure prefill tok/s before/after.
5. Log check: grep per-request `num_cached_tokens` for siblings 2 to confirm the Mamba-miss hypothesis before item 1.

## Rule / risk check
- Nothing above changes model weights, uses a draft model or caches responses; all are scheduler/KV-manager changes
  inside vLLM (allowed plugin territory). No UVM involved.
- Item 1 touches an internal field (`shared_prefix_boundary`) whose semantics may differ in later vLLM versions; pin
  to v0.34.0 and add an assertion test that sibling 2 hits.
- A wrongly placed checkpoint costs only ~50 MB (one Mamba state), never correctness: hashes still gate reuse.
