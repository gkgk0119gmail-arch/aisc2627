# FastServe: Fast Distributed Inference Serving for Large Language Models (arXiv 2305.05920, Wu et al.)

## Problem
FCFS run-to-completion serving suffers head-of-line blocking: one long job delays everything behind it (queueing up to 90%
of latency). Output length is unknown, so SRPT cannot be applied directly, but iteration-level (per-token) preemption is
free in autoregressive decoding and input length (known) predicts the first-iteration time.

## Key idea / mechanism
- **Skip-join Multi-Level Feedback Queue.** Queues Q1..Qn with quanta `q1 < q2 < …`, `q1` = minimum iteration time,
  `q_{k+1} = 2·q_k`. On arrival, profile-predict the first-iteration (prefill) time `t_init` and *skip-join* at the
  highest queue whose quantum ≥ `t_init` (so a long prompt does not burn the short queues' quanta and block short jobs).
  When a job exhausts its quantum it is demoted η levels. Starvation guard: any job waiting ≥ α (default 300 ms, tuned
  from the SLO) is promoted to Q1.
- **Proactive KV cache management.** Preempted jobs keep their KV; under pressure, inactive KV is offloaded to host memory
  and uploaded back before the job is rescheduled, pipelined with computation (decode step ≈60 ms vs ≈36 ms PCIe 4.0 ×16
  transfer of one job's KV for OPT-175B). Victim choice by *Estimated Next Scheduled Time*
  `ENST(i) = min(T_promote(i), T_execute(i))`, `T_execute(i) = (1/B) Σ_j T_execute(i,j)`, `T_execute(i,j) = Σ q_k` over
  queues between the two jobs' priorities; swap out the largest ENST first, swap in the smallest first. Idle KV slots are
  reserved for bursts based on arrival history. Strawmen rejected: deferring new jobs (degenerates to FCFS) and
  kill-and-recompute (wastes compute, can deadlock).
- Distributed: the first pipeline stage decides swaps; instructions ride with activations.

## Results claimed
OPT-13B/66B/175B FP16 on A100-40GB (1/4/16 GPUs); ShareGPT and Alpaca with Poisson arrivals; SLO 0.3 s per token (10×
a decode step). Throughput under the same mean / tail latency SLO: up to 31.4× / 17.9× vs vLLM v0.1.7, up to 74.9× vs
FasterTransformer; FastServe-FCFS trails FastServe by 2–4×. Ablations: skip-join MLFQ vs FCFS / naive MLFQ / fixed
priority: up to 8.9× / 1.87× / 13.9×. Proactive swapping vs recompute 2.7×, vs reactive swapping 1.7×; swap time <5% of
end-to-end latency.

## What vLLM v0.34.0 already does
- Continuous batching with chunked prefill removes most HOL blocking already (decoders keep stepping while a prompt is
  prefilled in `--max-num-batched-tokens` chunks); no time-quantum MLFQ.
- Preemption only on memory pressure, always *recompute* (no swap in V1): victim is `running[-1]` under fcfs or the
  lowest-`(priority, arrival)` request under `--scheduling-policy priority`. `--watermark f` keeps a fraction of blocks
  free at admission to avoid thrash.
- KV offload to host: `--kv-offloading-backend native --kv-offloading-size <GiB>` (OffloadingConnector). The connector
  handles `MambaSpec` groups in align mode (`resolve_mamba_align_size`, "Mamba depends on a single state"), so hybrid
  models appear supported, but this is untested by us; blocks evicted from GPU can be re-loaded instead of recomputed.
- `--max-num-active-seqs` caps the RUNNING set below `--max-num-seqs` (smaller decode batches without shrinking graphs).

## Applicability to AISC
- Job sizes are known from the request: prefill time ∝ prompt length (71–209k; or ~300 tokens if cached) and output ≤
  `max_tokens` (128 for next/blank, 1200 for summaries). FastServe's skip-join is therefore exact for us: cached siblings
  are "short" jobs, cold books are "long" jobs. The useful part is the *ordering*, not time-sliced preemption:
  preempting a 200k-token decoder with recompute costs 15–60 s of GPU and breaks its TPOT bound; with 349k tokens of KV
  (2 books) there is no slack for a third book's KV anyway.
- Scenario rules (book N arrives while N-1's 1200-token summaries decode):
  1. **Short-first among waiting requests**: cached + `max_tokens ≤ 128` → cached summaries → cold books (arrival order).
  2. **No preemption of decoders.** Rely on `scheduler_reserve_full_isl` (full prompt must fit before a cold admission)
     and `--watermark 0.02–0.05` so N's cold prefill is admitted only when N-2's blocks can be LRU-evicted without
     touching N-1. Avoid `--scheduling-policy priority` unless priorities are strictly arrival-monotone, otherwise the
     victim rule preempts the oldest summary.
  3. **Offload instead of recompute** for the two unavoidable cases: (a) a book's late sibling arriving after its blocks
     were evicted (backlog), (b) any preemption. With 512 GiB host RAM, `--kv-offloading-size 150` holds every book of
     the run (7.19M tokens × 16 KiB FP8 ≈ 110 GiB attention KV + Mamba checkpoints). Reload of 100k tokens ≈ 1.6 GiB at
     PCIe4 ≈ 0.1–0.2 s vs ~60 s recompute (3090) — the FastServe swap-vs-recompute argument, 2.7× in their setting,
     is >100× for our prompt lengths.
  4. **TPOT protection** (FastServe's SLO = 10× a decode step, same as ours): the binding constraint is a short decoder
     co-scheduled with a 2048-token prefill chunk. Use decode-only interleaving (`--prefill-schedule-interval 2`) rather
     than shrinking the chunk below the 1088 Mamba block.
- Total time is unaffected by 1–3 (cold prefills still start immediately); they remove recompute waste and bound TTFT of
  the cheap requests; 4 trades ≤10% prefill throughput for ~2× lower TPOT tails.

## Concrete action items
1. Smoke-test `--kv-offloading-backend native --kv-offloading-size 64` with the hybrid model on the 3090: check startup
   (offloading asserts `tokens_per_block % tokens_per_hash == 0` — satisfied with prefix caching on), then force an
   eviction (run 3 books back-to-back) and confirm the 3rd-book sibling or a re-run of book 1 reports
   `num_cached_tokens ≈ prompt_len` from the connector. Expected gain: eliminates all re-prefills under backlog; cost:
   pinned host memory (fine with 512 GiB) and PCIe traffic during prefill (write-through of every new block, ~16 KiB/tok).
2. `--watermark 0.03` (≈10k tokens of headroom) to reduce preempt/recompute cycles when a cold admission lands exactly
   at the pool limit; measure `num_preemptions` in logs (should be 0 in a healthy run).
3. Keep `--scheduling-policy fcfs`; implement short-first only as a waiting-queue reorder (scheduler subclass shared
   with the Preble/SGLang notes), not as priorities.
4. If offloading works, consider `--kv-cache-memory-bytes` unchanged (5.5 GiB) but allow the scheduler to admit book N
   when N-1 siblings are all running (their blocks are protected) — the offload makes the eviction of N-2 free.
5. `--prefill-schedule-interval 2` for the TPOT tail (see preble.md item 2); validate against the 10× TPOT bound on
   en_sum_next (single-run 72 ms → budget ~720 ms).

## Rule / risk check
- KV offload to host RAM is an official vLLM feature and not a response cache (KV is recomputable state, not outputs),
  and it does not touch UVM/managed memory, so the 24 GiB GPU cap is respected. It does extend effective cache beyond the
  GPU — worth confirming with the organisers alongside the UVA-embedding question.
- Offloading of Mamba state in align mode is new code in v0.34; a failed reload would surface as recompute (correct, just
  slow) or as an assertion at startup — test before adopting. Accuracy is unaffected (bit-identical KV copies).
- Time-sliced preemption (true MLFQ) is deliberately *not* recommended: recompute-based preemption of 100–200k-token
  jobs would violate the TPOT bound of the preempted summary.
