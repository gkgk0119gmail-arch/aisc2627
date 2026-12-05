# Orca: A Distributed Serving System for Transformer-Based Generative Models

Yu, Jeong, Kim, Kim, Chun (SNU / FriendliAI) — OSDI 2022. Source read: full PDF (§3 challenges, §4 design, §6 eval).

## Problem
Serving systems (Triton + FasterTransformer) schedule at **request granularity**: a batch is fixed until every request
in it finishes. Autoregressive generation needs a variable number of iterations per request, so (C1) early-finished
requests keep occupying the batch (wasted compute, delayed return) and late-arriving requests wait for the whole batch
(queueing delay, Fig. 3). (C2) Batching arbitrary requests is hard because requests at different phases (prefill vs
decode) or different token positions have differently shaped attention tensors.

## Key idea / mechanism
- **Iteration-level scheduling (S1)**: the scheduler calls the engine for *one iteration* on a selected set of
  requests, receives one token per request, returns finished requests immediately and may add newly arrived
  requests on the very next iteration. Scheduler ↔ engine interact every iteration (request pool, Fig. 4).
- **Selective batching (S2)**: non-attention ops (QKV/out linear, LayerNorm, Add, GeLU/MLP) are position-wise, so the
  batch is flattened to a [Σ tokens, H] tensor with no batch dimension; attention is split per request (Split → per-
  request attention → Merge) because it has no weights and so gains nothing from batching. Mixed prefill (initiation
  phase) and decode (increment phase) tokens can thus be in the same iteration. An **Attention K/V manager** keeps each
  request's K/V until the scheduler frees it.
- **Scheduling algorithm (§4.2, Alg. 1)**: iteration-level **FCFS** (an earlier request has run ≥ as many iterations
  as a later one), bounded by **max batch size** (`max_bs`, the operator's throughput-vs-latency knob with diminishing
  returns) and by memory: when a request is first scheduled, `max_tokens` (prompt + max generation) K/V **slots are
  reserved** against `n_slots`; admission is refused if the reservation would not fit → no deadlock from K/V growth.
  `n_slots` is simply "as large as memory allows"; `max_bs` needs tuning.
- **Distributed engine (§4.1)**: intra-layer (tensor) + inter-layer (pipeline) parallelism; control plane (gRPC) separate
  from data plane (NCCL) so workers do not CPU-GPU synchronize per iteration; pipelining across batches without
  micro-batches by keeping `n_workers` batches in flight. Fused kernels; per-request attention kernels are fused by
  concatenating thread blocks.

## Results claimed
- GPT-3 13B/101B/175B/341B, fp16, A100 40 GB (up to 4 VMs × 8 GPUs), max seq len 2048, synthetic Poisson trace with
  input U(32, 512) and generation U(1, 128) tokens, no EOS.
- Engine microbenchmark: Orca ≈ FasterTransformer per batch (slightly slower from unbatched attention); up to 47 %
  faster for 175B thanks to control/data-plane separation. FT cannot run batch ≥ 8 (13B) because it pre-allocates
  K/V for the max sequence length per request.
- End-to-end: order-of-magnitude higher throughput at equal latency; headline **36.9×** (175B: 6.81 req/s vs 0.185
  req/s at 190 ms median normalized latency). Larger `max_bs` raises Orca's throughput without hurting latency in
  their setting, but they state this is not guaranteed for arbitrary hardware/workloads — tune `max_bs` to the
  latency budget. FT's best is (max_bs, microbatch) = (1,1) or (8,8); larger FT batches hurt due to heterogeneous
  lengths.

## Applicability to AISC
- Everything Orca introduced is already in vLLM V1 (continuous batching, flattened token batch, per-request paged
  attention, FCFS). The transferable content is the **scheduling-policy framing**:
  1. *Admission by reservation.* Orca refuses a request unless its full `max_tokens` fits. Our analogue: a new book
     (71k–209k tokens, 1.1–3.3 GiB FP8 + 48 MiB Mamba state) must not be admitted unless its whole prompt plus
     outputs fits beside the running book(s); otherwise V1 preempts (recompute) and a 120k-token prefill is lost.
     vLLM V1 has `scheduler_reserve_full_isl=True` (full ISL checked at admission) — keep it.
  2. *max batch size as the latency knob with diminishing returns.* Our decode batch is ≤ 6 siblings of ≤ 2 resident
     books, so `--max-num-seqs 16` is already non-binding; the binding limit is KV capacity (two books). Raising
     max-num-seqs buys nothing; lowering it below 12 could block the 6 siblings of two books.
  3. *Iteration-level FCFS.* Orca's property ("earlier request has run ≥ iterations") is what vLLM's `fcfs` policy
     gives. For our 6-per-book structure a strict FCFS is actually good: siblings arrive close together and share the
     resident prefix. vLLM's `--scheduling-policy priority` would let us prefer requests whose book is already resident
     (cache-aware admission) — v0.34.0 also offers `--cache-aware-admission-window N` which does exactly this reorder
     within the first N waiting requests under FCFS.
- Orca's *hybrid* batches (full prefill + decodes in one iteration) are what Sarathi later identifies as the generation
  stall; Orca's own recipe for latency was "lower the batch size", which does not help us since our stall comes from a
  single 120k-token prefill, not from batch size. See sarathi-serve.md for chunking.
- Control/data-plane separation, pipelining and TP are N/A on one GPU. The point that "attention has no weights, so not
  batching it costs little" explains why our per-request paged attention is not the bottleneck; weight reads (15 GiB
  per decode step) are, which is why batching siblings' decodes together matters.

## Concrete action items
1. **Keep Orca-style reservation admission**: do not disable `--scheduler-reserve-full-isl`; verify in server.log that
   preemptions are 0 across the bench. Expected gain: avoids catastrophic recompute of a book. Cost: head-of-line
   waiting of the third book (acceptable: it would not fit anyway).
2. **Pin concurrency to the KV budget**: `--max-num-active-seqs 12` (≤ `--max-num-seqs 16`) as an explicit cap = 2 books
   × 6 siblings, leaving `max-num-seqs`/cudagraph capacity untouched. Expected: no behavioural change today, protection
   against over-admission if `--max-model-len` or the pool is retuned. Cost: none.
3. **Cache-aware FCFS**: try `--cache-aware-admission-window 8 --cache-aware-admission-threshold 0.5` so that a waiting
   sibling whose book is resident is admitted ahead of a cold book that would need eviction. Expected gain: higher
   prefix-hit rate (today ~83 %), fewer cold prefills; this is Orca's FCFS relaxed exactly where our workload benefits.
   Cost: a cold book waits a bit longer (TTFT max must stay < 10× solo). Alternative: `--scheduling-policy priority`
   with a thin proxy that sets `priority` by book residency (more code, same effect).
4. **Measure the `max_bs` curve once on A100**: decode step time at batch 1/2/4/6 with 120k contexts; if step time is
   flat (memory-bound, as Orca/Sarathi predict), then batching all siblings' decodes is free and we should favour
   admitting all 6 siblings quickly over admitting the next cold book.

## Rule / risk check
- Scheduler flags only; no model/weight/draft/response-cache changes. FCFS vs priority ordering changes nothing about
  outputs (greedy decoding is per-request), so accuracy is unaffected.
- Risk: `cache_aware_admission_window` is a new V1 feature (v0.34.0); check it is honoured for hybrid models and that
  reordering does not starve a cold book past its TTFT bound (the eval is per-request, not P90).
- `--max-num-active-seqs` must be ≤ `--max-num-seqs` or startup fails.
