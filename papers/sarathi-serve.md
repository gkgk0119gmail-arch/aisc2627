# Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve

Agrawal, Kedia, Panwar, Mohan, Kwatra, Gulavani, Tumanov, Ramjee — OSDI 2024, arXiv 2403.02310 (v3).
Source read: full PDF (motivation §3, design §4, evaluation §5 incl. ablations §5.4).

## Problem
Iteration-level schedulers (Orca, vLLM) are *prefill-prioritizing*: whenever memory frees up they run the full prefill
of new requests, which pauses all ongoing decodes for the whole prefill time — a **generation stall** of seconds for
long prompts (Fig. 1a: Yi-34B, arxiv-summarization) and a P99 TBT (time-between-tokens) that explodes with load.
Decode-prioritizing request-level batching (FasterTransformer) has low TBT but low throughput. Pipeline-parallel
deployments additionally suffer bubbles because prefill and decode micro-batches have wildly different runtimes.

## Key idea / mechanism
- **Cost analysis (§3.1)**: prefill throughput saturates at a single request of ~512 tokens (Mistral-7B, A100);
  decode throughput grows almost linearly with batch size because decode is memory-bound. Linear layers are > 80 % of
  time even at long context; the cost of one decode token in the linear layers ≈ 128 prefill tokens. Linear-layer time
  is flat from 128 to ~512 tokens and linear afterwards (theoretically compute-bound at ~200 tokens on A100, in
  practice ~500–600 with TP). Takeaway: a decode batch has compute slack that can absorb prefill tokens "for free".
- **Chunked-prefills (§4.1)**: split a prompt into near-equal chunks and run one chunk per iteration. Each chunk's
  attention re-reads the KV of all earlier chunks (N chunks → chunk i's KV loaded N−i times), but attention stays
  compute-bound even for small chunks; the real overheads are lower GPU utilization and fixed kernel-launch costs.
- **Stall-free batching (§4.2, Alg. 3)**: a per-iteration **token budget τ**. Build each batch as: (1) all running
  decodes (1 token each), (2) the next chunk of any partially-prefilled request, (3) new requests, each receiving a
  chunk sized to the *leftover* budget. Decodes are never skipped, so TBT is bounded by the time of one τ-token hybrid
  batch and is nearly independent of prompt length. Naive hybrid batching (Orca: full prefill + decodes) raised TBT by
  up to 28.3× over a decode-only batch; chunked hybrid batches keep it tightly bounded (Fig. 9).
- **Choosing τ (§4.3)**: two competing forces — smaller τ ⇒ lower per-iteration latency (TBT), larger τ ⇒ less
  chunking overhead and higher prefill efficiency. Procedure: one-time profiling of batches with different token
  counts, then set τ = the maximum tokens that fit in the TBT SLO. Also: **tile quantization** (chunk 257 vs 256 cost
  +32 % prefill time — keep τ aligned to the matmul tile), and for PP smaller τ reduces bubbles. They use the Vidur
  simulator to pick τ per deployment. Implemented on vLLM with FlashAttention-2 / FlashInfer paged chunk prefill.

## Results claimed
- Models/HW: Mistral-7B (1×A100), Yi-34B (2×A100 TP2), LLaMA2-70B (8×A40 TP4-PP2), Falcon-180B (2 nodes TP4-PP2).
  Datasets: openchat_sharegpt4 (median prompt 1730 tok) and arxiv_summarization (median 7059 tok), Poisson arrivals.
- SLO definition: P99 TBT ≤ 5× (strict) / 25× (relaxed) the undisturbed decode-iteration time (prefill 4k, batch 32):
  Mistral-7B 0.1 s / 0.5 s, Yi-34B 0.2 s / 1 s, 70B and 180B 1 s / 5 s. Capacity = max QPS meeting the SLO (median
  scheduling delay ≤ 2 s). Token budget 512 under strict SLO, 2048 under relaxed (1536 for 70B PP).
- Capacity gains vs vLLM: up to 2.6× (Mistral-7B), 3.7× (Yi-34B, strict), 4.3× (LLaMA2-70B PP), 5.6× (Falcon-180B PP);
  vs Orca up to 4.0× / 6.3×. vLLM's capacity is flat across max batch size 32/64/128 because it is TBT-capped by
  stalls, not memory-capped (Fig. 12).
- Chunking overhead (Fig. 14, Yi-34B): ≤ ~25 % extra prefill time at chunk 512, almost negligible at 2048.
- Ablation (Table 4, Yi-34B, τ = 1024): chunked-prefills alone raises TTFT (0.53→1.04 s) but cuts P99 TBT
  (0.68→0.17 s); hybrid-batching alone keeps TBT high; combined gives TTFT 0.76 s / TBT 0.14 s.

## Applicability to AISC
- This is the paper closest to our actual bottleneck. Our prompts are 71k–209k tokens: a cold book is 65–190 chunks of
  1088 tokens. Every decode step of any request that overlaps a book prefill pays the chunk time: this is exactly why
  TPOT rose when two books fit (v1: TPOT mean 151 vs 127 ms, max 749 ms) and why **en_sum_next (43 output tokens)
  has the worst TPOT ratio** (736 ms vs 72 ms single = 10.2×, right at the 10× rule): a short output overlapping a
  prefill is Sarathi's generation-stall victim.
- Sarathi's SLO definition (k× undisturbed decode time) is the same shape as the eval rule (10× single-run TTFT/TPOT),
  and its "capacity" is our QPS-under-SLO. So their recipe applies literally: **profile step time vs token budget on the
  A100, pick the largest budget whose hybrid-step time keeps every request's TPOT under 10× its solo value**.
- Difference from the paper: our decode batch is tiny (≤ 6 siblings, usually 1–3) and each decode carries a 100k+
  context, so the "decode has slack" argument is weaker per step but prefill still dominates total GPU time (≈ 10
  cold books × 120k tokens ≈ 1.2M prefill tokens vs ≈ 19k decode steps in total). Chunk size therefore trades
  *prefill throughput* (hence TTFT/backlog of the next book) against *TPOT of the overlapped siblings*.
- Hybrid-Mamba twist: `align` prefix caching forces chunk boundaries to multiples of 1088 (FP8). The scheduler's
  `_mamba_block_aligned_split` rounds the per-request chunk down to the block; with `--max-num-batched-tokens 2048`
  a lone prefill likely gets 1088 tokens per step and 960 tokens of budget are only usable by other requests. The
  paper's tile-quantization point becomes "quantize to 1088" for us (v2_cap512 < block size collapsed: TPOT 23 s).
- No pipeline parallelism, so the bubble results do not apply.

## Concrete action items
1. **Sweep the token budget in multiples of the block**: `--max-num-batched-tokens` ∈ {1088, 2176, 3264, 4352} (FP8).
   For each, record prefill tok/s (TTFT of cold books, backlog) and max TPOT/solo-TPOT ratio per request type.
   Sarathi's rule: choose the largest τ with P99 (for us: max) TBT under the SLO. Expected: 2176 raises prefill
   efficiency over the effective 1088 today (paper: chunk 512→2048 removes up to ~25 % overhead) while TPOT of overlapped
   decodes roughly doubles per step — must stay < 10× solo. Cost: one bench run per setting (`scripts/bench_scaled.py`,
   TIME_SCALE=3).
2. **Protect short-output requests from the stall**: `--long-prefill-token-threshold 1088` (+ optionally
   `--long-prefill-token-threshold-adaptive`) caps a long prompt's share of the budget whenever more than one request is
   present, so a sibling's 300-token suffix prefill (or its decode) is scheduled in the same step instead of waiting
   behind the book. This is Sarathi's stall-free rule inside vLLM V1 (running decodes are already scheduled first; the
   threshold only matters when a second prefill contends). Expected gain: lower TTFT for siblings, bounded TPOT.
   Cost: the cold book's prefill stretches when siblings are present.
3. **Decode-priority knob if TPOT still breaches**: `--prefill-schedule-interval N` admits prefill only every N steps
   (decode-only steps in between). N = 2 halves the stall frequency for overlapped decodes but also halves prefill
   rate → longer backlog. Only use if action 1 cannot meet the TPOT rule; measure TTFT max against its 10× rule.
4. **Profile, do not guess (Sarathi §4.3)**: add a micro-benchmark that runs one 120k-token prefill with 0/1/2 attached
   decodes at each τ and logs step time; A100 numbers differ from the throttled 3090 (prefill 1.3–1.9k tok/s locally).
5. Keep `--max-num-seqs 16`: Sarathi shows vLLM capacity does not improve with larger max batch once TBT-bound; our
   concurrency is bounded by two books' KV anyway, and the cudagraph capture ≤ 32 covers it.

## Rule / risk check
- Pure scheduler configuration; no model, weight, draft-model or response-cache change. All flags exist in v0.34.0
  (`SchedulerConfig.max_num_batched_tokens`, `long_prefill_token_threshold[_adaptive]`, `prefill_schedule_interval`).
- Risk: chunk split interplay with Mamba `align` is the least-understood piece (v2_cap512 regression). Verify from
  server.log the tokens scheduled per step before trusting any budget change; keep every cap ≥ and a multiple of 1088.
- Risk: larger budgets raise peak activation memory (vLLM accounted 0.35 GiB at 2048); re-check `gpu_mem.csv` peak
  stays under the 24 GiB cap with the 5.5 GiB fixed KV pool.
