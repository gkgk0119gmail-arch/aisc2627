# Preble: Efficient Distributed Prompt Scheduling for LLM Serving (arXiv 2407.00023, Srivatsa et al.)

## Problem
Long, shared prompts (tool-use, agents, video QA, long-document QA; prompt:output ratios up to 2000:1) make prefill the
dominant cost. Across GPUs, routing for prefix reuse (locality) conflicts with load balancing; within a GPU, FCFS ignores
which waiting requests are cheap because their prefix is cached.

## Key idea / mechanism
- **Global radix tree + E2 (exploit/explore) placement.** Match the prompt: `cached_len` vs `missed_len`.
  If `missed_len < cached_len` (matched prefix > 50% of the prompt) → *exploit*: send to the GPU holding the longest match
  (ties by load). Otherwise → *explore*: send to the GPU with the lowest cost
  `L_i + M_i + P_i`, where `L_i = Σ_{r∈window H} (PT_r + DT_r)` (regression-estimated prefill + decode load over the
  last H=3 min), `M_i = Σ_{j∈evicted} PT_j · N_j` (recompute cost of nodes that would be evicted, weighted by their hit
  rate `N_j` = requests sharing node j / requests on GPU in H), `P_i` = prefill time of the missed tokens.
- **Prefill/decode balancing:** before the cost comparison, a GPU whose decode ratio exceeds `ImbalR` receives the request
  (fully cached requests ≈ decode units; uncached ≈ prefill units).
- **Rebalancing / autoscaling:** if the heaviest GPU exceeds the lightest by `Th_bal`, redirect exploiting requests; if a
  prefix's queueing time doubles over H, replicate the prefix and split its subtree across GPUs.
- **Per-GPU priority wait queue (local scheduler, iteration-level):** split waiting requests into P priority groups by
  cached-token percentage (63% cached, P=10 → group 6). Each batch takes slots *proportionally* across groups (e.g. of 55
  slots: 10 from group 10, 9 from group 9, …) so cached requests go first but uncached ones are never starved.
- Eviction is local LRU on tree nodes; the global tree is updated asynchronously.

## Results claimed
Mistral-7B on 2–4 A6000, Llama-3-70B on 8 H100 (TP4 × DP2); workloads Toolbench (1.8k prompt / 43 out), ALFWorld (2.3k /
16), APPS programming (3.9k / 190), NExT-QA video (9.9k / 4), LooGLE long-doc QA (23.5k / 16); Poisson + Azure traces.
vs SGLang round-robin: 1.5–14.5× average and 2–10× p99 latency. Smallest gains on programming (longest decode).
Ablation: E2 → +rebalancing/autoscale → +prefill/decode awareness → +priority queue; the priority queue improves p99 but
not mean latency. Scheduler overhead 245–2931 req/s.

## What vLLM v0.34.0 already does
- Single GPU, so E2 placement, rebalancing and autoscaling do not apply.
- Local priority by cached percentage: `--cache-aware-admission-window` reorders the first N waiting requests by cached
  tokens (deepest first), which is Preble's priority grouping with P=∞ and no proportional mixing (cold requests behind
  the window are simply later). `--scheduling-policy priority` uses the request's `priority` field (OpenAI body field,
  default 0; the eval client sends none) — lower value first, arrival breaks ties, and the preemption victim becomes the
  lowest-priority running request.
- Prefill/decode balancing exists only as `--prefill-schedule-interval N` (decode-only steps between prefill steps) and
  `--long-prefill-token-threshold` (cap per-request prefill tokens per step when other requests are present).

## Applicability to AISC
- Preble's premise (prompt ≫ output; `missed_len` vs `cached_len`) fits exactly: siblings 2–6 have `cached_len ≈ 99.8%`,
  so by E2 they are pure "decode units" and should be scheduled as such; sibling 1 is a pure "prefill unit".
- Scenario: book N's requests arrive while N-1's summaries (1200 output tokens) decode, KV ≈ 2 books.
  Preble-derived rules for one GPU:
  1. **Cached-first with proportional admission.** Waiting siblings (cached ≥ 99%) are admitted every step; a cold book
     is admitted only if `free_blocks ≥ full prompt` (vLLM `scheduler_reserve_full_isl`, default on) — this prevents the
     cold prefill from forcing eviction of N-1 blocks that waiting N-1 siblings still need (Preble's `M_i` term: evicting
     a node with high hit rate `N_j` is expensive; a book with expected siblings has `N_j ≈ 6`).
  2. **Decode-ratio balance.** When ≥1 running request has ≤128 remaining `max_tokens` (next/blank), interleave decode-only
     steps (`--prefill-schedule-interval 2`) so a 43-token output does not see 2048-token prefill steps for every token
     (observed 736 ms TPOT = 10× bound). Prefill throughput loss is small because decode-only steps are ~50 ms vs ~700 ms
     prefill steps on the 3090.
  3. **Eviction weighting.** Preble weights eviction cost by hit rate; for us the proxy is "siblings seen so far < 6 and
     age < ~90 s". Implementable as: do not admit a cold request whose allocation would need to evict blocks of such a
     book (check `request.num_cached_tokens` lineage via block hashes or a per-book counter keyed on the first 1088-token
     block hash).
  4. Priority groups map onto our three request kinds: group A = cached + `max_tokens ≤128`, group B = cached + summary,
     group C = cold. Serve A then B each step; admit C when memory allows (it runs concurrently; it does not wait for B
     to finish decoding).
- Total time: the critical path is 10 cold prefills (~1.2M tokens) plus the last book's summaries. None of the rules
  delay cold prefills except for memory protection, so total time is unaffected; they only remove avoidable
  re-prefills and shorten TTFT of the five cheap siblings per book.

## Concrete action items
1. `--cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0` — Preble's cached-first local queue.
2. `--prefill-schedule-interval 2` — measure TPOT max for en_sum_next/blank and prefill tok/s; expect TPOT max to drop
   roughly 2× with <10% prefill slowdown. Try 3 only if the 10× TPOT bound is still violated.
3. `--long-prefill-token-threshold 1088` (must stay ≥ Mamba block size; the 512 cap in v2 broke scheduling): bounds the
   per-step prefill share when decoders are present. Compare against item 2; do not stack both without measuring.
4. Custom `--scheduler-cls` (same subclass as in sglang-radixattention.md): per-book sibling counter keyed on the hash of
   the first full block; refuse admitting a cold request if its blocks would come from a book with `siblings_seen < 6`
   and `age < 90 s` while waiting siblings exist. Expected gain: avoids worst-case 100–200k-token re-prefill under
   backlog (3090-scale load); on the A100 near the arrival ceiling it is a safety net.
5. Do not use `--scheduling-policy priority` to emulate the groups: it changes the preemption victim to the
   lowest-priority *running* request, which would preempt (recompute) a 200k-token summary decoder.

## Rule / risk check
- All items are scheduler flags or a scheduler subclass; no model/weights/draft/response-cache changes. Allowed.
- Item 2/3 trade prefill throughput for TPOT; the eval ceiling is set by arrivals (≈0.108 req/s), so a small prefill
  slowdown is free as long as the backlog does not grow — verify with TIME_SCALE=3 runs.
- Item 4 holds back a cold request only while memory is contended; worst-case TTFT delay = time for waiting siblings to
  be admitted (seconds), far inside the 10× bound.
