# SGLang: Efficient Execution of Structured Language Model Programs — RadixAttention (arXiv 2312.07104, Zheng et al.)

## Problem
Multi-call LLM programs (few-shot, multi-turn, tree-of-thought, agents) share long prompt prefixes; serving systems
recomputed the KV cache for every call. Goal: automatic, program-agnostic KV reuse across requests plus a scheduler that
keeps the reuse rate high.

## Key idea / mechanism
- **Radix tree over token sequences → KV tensors.** Edges hold variable-length token runs; KV is paged with one token per
  page (so any split point is representable). The tree lives on the CPU; maintenance overhead ≈0.3% (0.2 s of 74.3 s).
- **Reference counting + LRU eviction.** Each node has a ref count of running requests using it; nodes with ref>0 cannot
  be evicted. Eviction removes the *least recently used leaf*; shared ancestors survive until they become leaves.
  No separate cache pool: cached tokens and running requests share one memory pool, so under load the whole cache can be
  evicted to grow the batch.
- **Cache-aware scheduling (Algorithm 1), per step:** match every waiting request against the tree → sort waiting by
  matched prefix length (longest first; FCFS among ties) → admit requests while they fit in `free + evictable` memory,
  incrementing ref counts of their matched nodes → allocate (evicting LRU leaves as needed) → run → on finish, decrement
  ref counts and insert the finished sequence (prompt + output) into the tree.
- **Theorem 3.1:** offline, visiting the radix tree in DFS order achieves the optimal hit rate when the cache is at least
  as large as the longest request; longest-shared-prefix-first is a valid DFS order (each edge computed exactly once,
  since an edge stays cached while its subtree is processed). Online arrivals only approximate DFS on the new subtree.
- **Frontend hint:** for `fork`, the frontend first sends the shared prefix so it is inserted before the branches arrive.
- Multi-GPU: TP shards the KV, tree logic unchanged; DP uses per-worker subtrees plus a weakly-consistent meta-tree
  router with prefix affinity.

## Results claimed
Up to 6.4× throughput and 3.7× lower latency vs Guidance / vLLM / LMQL (Llama-7B/70B, A10G/A100). Cache hit rates 50–99%
across benchmarks; cache-aware scheduling reaches ~96% of the optimal hit rate on average. Multi-turn chat speedup is
large for short outputs and almost absent for long outputs (decode-bound). Production: 52.4% / 74.1% hit rate in Chatbot
Arena. Limitation stated by the authors: greedy longest-prefix-first can starve requests; fair scheduling is future work.

## What vLLM v0.34.0 already does
- Hash-block prefix caching with LRU free queue (`FreeKVCacheBlockQueue`, tail blocks freed first) — equivalent to the
  radix tree at block granularity (1088 tokens with FP8 KV + Mamba align; `--prefix-match-unit` can refine matching
  for attention but Mamba hits still need a state at a 1088 boundary).
- Ref-count protection: blocks of running requests are never evicted (same as SGLang).
- `--cache-aware-admission-window N` + `--cache-aware-admission-threshold t`: within the first N waiting requests,
  reorder by `(-num_cached_tokens, arrival)` once KV usage ≥ t. This is SGLang's cache-aware scheduling restricted to a
  window and to `fcfs`; it is a *reordering among peers*, blocked or partially computed requests are not moved past.
- No DFS/longest-prefix insertion for *in-flight* prefixes: a sibling arriving while the first request is still
  prefilling matches only the blocks already full and cached.

## Applicability to AISC
- Our workload is the ideal RadixAttention case: a 6-wide fan-out on a 70–210k-token prefix. In tree terms each book is
  one long edge with 6 short leaves (~220–320 tokens). The DFS argument says: finish all leaves of book N-1 before
  computing book N's edge if memory holds <2 books. With KV ≈ 349k tokens (2 books) we can hold the current and the
  next book, so DFS is "siblings of N-1 first, then book N's cold prefill, then N's siblings".
- Online reality: book N's request 1 arrives before N-1's six siblings are done (Poisson 0.1/s, siblings within ~1 min).
  Rules that approximate DFS while bounding tail latency:
  1. Waiting queue order key = `(-cached_tokens, max_tokens, arrival)`: fully cached siblings first (they cost
     ~300 + ≤1088 recompute tokens), among them the 128-max-token next/blank requests before 1200-token summaries,
     then cold requests in arrival order. Do not use pure longest-prefix-first: a cold book would starve forever only if
     siblings kept arriving, which they do not (6 per book), so starvation is bounded (~1 min) — acceptable.
  2. Never let a cold prefill evict blocks that a *waiting* sibling needs: the window-based reorder does this implicitly
     (sibling admitted first increments its ref counts). Keep the LRU default otherwise — book N-2 is the correct victim.
  3. Cold prefill of book N runs concurrently with N-1 decoders; TPOT of decoders inflates by the prefill step time
     (observed up to 736 ms = 10× on the 3090 for a 43-token en_sum_next). SGLang has no answer here; see preble.md /
     fastserve.md for chunk-size and decode-step interleaving.
- Theorem caveat: "cache ≥ longest request" holds (349k > 209k), so each book edge is computed once as long as
  siblings do not arrive after the book was evicted; eviction of N-1 only happens when book N+1 starts, ≥60–120 s after
  N-1's first arrival, by which time N-1's siblings have all arrived (and usually finished).

## Concrete action items
1. `--cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0` (keep `--scheduling-policy fcfs`).
   Expected: siblings never wait behind a cold prefill in the queue; prevents the "Running 1 / Waiting 23" pattern seen
   on the 3090 from evicting a live book. Cost: ≤16 prefix lookups per step (negligible).
2. Custom `--scheduler-cls aisc_patches.sched.AiscScheduler` overriding `_reorder_waiting_by_cached_prefix` to use the
   key `(-cached, sampling_params.max_tokens, arrival)` (SGLang order + short-job-first tie-break). ~30 lines, keeps all
   fcfs preemption semantics (victim = `running[-1]`, i.e. the newest admission, never an older decoder).
3. Verify hit accounting in logs: expected prefix hit rate ≈ 5/6 = 83% of *queried* tokens (observed ~83%). A lower
   value indicates sibling-2 Mamba misses (see marconi.md item 1).
4. Optional: `--prefix-match-unit 64` so attention hits can land inside a 1088 block; useful only after Mamba junction
   pinning, since the hybrid hit is the minimum over groups.

## Rule / risk check
- Pure scheduler/queue changes; no model, quantisation, draft, or response cache. Allowed.
- Reordering is bounded by the window and by the 6-per-book arrival structure, so the 10× per-request TTFT bound is not
  threatened; worst-case a cold request waits for ≤5 cheap sibling admissions (~seconds).
- `--cache-aware-admission-window` is ignored under `--scheduling-policy priority`; choose one of items 1/2, not both
  with priority.
