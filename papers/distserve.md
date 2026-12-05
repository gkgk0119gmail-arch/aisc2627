# DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving

Zhong, Liu, Chen, Hu, Zhu, Liu, Jin, Zhang — OSDI 2024, arXiv 2401.09670 (v3).
Source read: full PDF (§2.3 problems, §3 tradeoff analysis, §4 method, §6 evaluation, §7 discussion, App. A).

## Problem
Colocating prefill and decode on the same GPUs (continuous batching) causes **prefill–decode interference**: one
prefill in a decode batch stretches every decode step (TPOT), and decodes attached to a prefill lengthen TTFT
(Fig. 2). It also **couples** resource/parallelism choices of two phases with different needs. Under SLOs on both TTFT
and TPOT, operators over-provision. Metric: **per-GPU goodput** = max request rate such that ≥ X % (90 %) of requests
meet *both* TTFT and TPOT SLOs, per GPU provisioned. Example (13B, 1×A100, in 512 / out 64): colocated 1.6 rps;
prefill-only 5.6 rps, decode-only 10 rps → 2 prefill + 1 decode GPU = 3.3 rps/GPU (2.1×).

## Key idea / mechanism
- **Disaggregate**: prefill instances compute the prompt and first token, then ship the KV cache to decode instances
  (pull-based to buffer bursts in prefill GPU memory). Each phase gets its own batch policy and parallelism.
- **Prefill analysis (§3.1)**: prefill is compute-bound once a single request exceeds a threshold L_m (≈ 512 tokens for
  a 13B model on A100); batching beyond L_m only lengthens the step for everyone, so prefill batches stay small.
  Prefill behaves like an **M/D/1 queue**: Avg TTFT = D + R·D²/(2(1−R·D)) (D = prefill time, R = arrival rate); intra-op
  parallelism cuts D (good at low rate / tight SLO), inter-op scales rate (good at high rate).
- **Decode analysis (§3.2)**: bandwidth-bound; batching is the lever; intra-op reduces TPOT with diminishing returns,
  inter-op scales throughput linearly; replication is a competitive option for models that fit one GPU.
- **On chunked prefill (§2.3)**: piggybacking "alleviates but does not eliminate" interference and "trades TTFT for
  TPOT": a chunk below L_m runs the GPU under-utilized while sharing the step with decodes; a chunk near L_m leaves
  little room for decodes; chunking re-reads earlier KV, O(N²) chunk loads for N chunks. In §7 they concede that in
  throughput-oriented or **resource-constrained (few/one GPU) settings non-disaggregated systems with chunked prefill
  are preferable**, and that long contexts amplify interference.
- **Placement (§4)**: simulator (FLOP/byte latency model fitted by profiling, App. A; < 2 % error vs real) enumerates
  parallelism configs for each phase, binary-searches the max rate meeting the attainment target, replicates to the
  traffic. Low-node-affinity variant keeps prefill and decode segments of the same pipeline stage on one node so the
  KV transfer uses NVLink. KV transfer: 1.13 GB for a 512-token OPT-66B request, 90 Gbps at 10 rps; < 0.1 % of latency,
  95 % of transfers < 30 ms. FCFS dispatch to shortest queue; prefill batches sized to ≈ L_m tokens to limit bubbles.

## Results claimed
- Testbed 4 nodes × 8 A100-80GB, OPT-13B/66B/175B, FP16. Workloads and SLOs (Table 1): chatbot ShareGPT (13B: TTFT
  0.25 s / TPOT 0.1 s), code HumanEval 66B (0.125 s / 0.2 s), **summarization LongBench 66B (TTFT 15 s / TPOT 0.15 s)**.
- vs vLLM at 90 % attainment: chatbot 2.0–4.6× rate, 1.8–3.2× tighter SLO; code 5.7× rate, 1.4× tighter; summarization
  **4.3× rate and 12.6× tighter SLO** (long inputs → vLLM colocation blows TPOT). vs DeepSpeed-MII (chunked prefill):
  1.6–7.4× rate; MII "struggles to meet TTFT as a sacrifice for better TPOT" because chunked prefill is slower than
  full prefill. At 99 % attainment still 3–8× vs vLLM.
- Chosen placements (App. B): e.g. OPT-66B prefill TP4, decode TP2-PP2; 175B prefill TP3-PP3, decode TP4-PP3.

## Applicability to AISC
- **Disaggregation itself is impossible** (one A100, one model copy, 24 GiB). The paper's own §7 says the single-GPU
  case should stay colocated with chunked prefill. What transfers:
  1. **Goodput is our objective, with 100 % attainment.** The eval scores QPS only if *every* request meets 10× solo
     TTFT and TPOT (and accuracy ≥ 60 %). So we should evaluate every config by "max over requests of TPOT/solo-TPOT and
     TTFT/solo-TTFT" — the paper's *SLO scale* sweep — not by mean throughput. v1_s3 shows the margin: TPOT max 736 ms
     for en_sum_next vs solo 72 ms ≈ 10.2×, i.e. the goodput-binding constraint is TPOT of short-output requests.
  2. **Our workload is their summarization case**: long inputs, loose TTFT, tight TPOT. Their finding (12.6× tighter
     SLO possible when decode is isolated from prefill) quantifies how much TPOT headroom we lose to colocation, and
     says where to spend effort: isolating overlapped decodes from the chunk step (chunk size, decode-only steps).
  3. **M/D/1 view of prefill**: per cold book D ≈ 120k tok / prefill rate (3090: ~75 s; A100 perhaps 25–40 s);
     book arrival rate R ≈ 10 books / 554 s ≈ 0.018 s⁻¹ → R·D ≈ 0.5–1.3. We sit at or past the knee where queueing
     delay dominates TTFT; the only way to lower it on one GPU is lowering D (prefix hits, efficient chunk size, no
     recompute) — not scheduling tricks. Prefill of a cold book is also far above L_m, so batching two cold books
     together gains nothing (Takeaway: never run two cold prefills concurrently; serialize them).
  4. **Time-sliced "disaggregation"**: vLLM v0.34.0's `--prefill-schedule-interval N` gives decode-only steps between
     prefill steps — the single-GPU analogue of a decode instance. It directly buys TPOT at the cost of prefill rate
     (1/N), i.e. the TTFT/TPOT trade DistServe describes.
  5. **KV transfer cost analysis** supports host-RAM KV offload: a 120k-token FP8 book is ~1.9 GiB; over PCIe 4 x16
     (~25 GB/s) ≈ 80 ms, negligible next to a 30 s prefill. Our 512 GiB host RAM is the "decode instance's buffer".
  6. **Simulate before you run**: their fitted latency model picks configs in minutes. We have `scripts/bench_scaled.py`
     (TIME_SCALE) as the slow equivalent; a tiny per-step model (prefill tok/s, decode step ms vs batch and context)
     fitted from one A100 run could pre-screen chunk size / interval combinations.

## Concrete action items
1. **Adopt the goodput scoreboard**: extend `scripts/analyze.py` to print, per request type, max(TTFT/solo) and
   max(TPOT/solo) using the single-run table as solo values, plus the number of requests > 0.9 of the 10× bound.
   Expected gain: config choices become SLO-driven. Cost: script only.
2. **Serialize cold prefills; overlap only decodes**: today two cold books may be prefilled concurrently when the pool
   has room. Enforce one cold prefill at a time via `--long-prefill-token-threshold` (so a second long prompt only
   gets leftover budget) or `--max-num-active-seqs`; expected: shorter TTFT for the first book, same total prefill
   work (prefill is compute-bound above L_m, per §3.1).
3. **Test `--prefill-schedule-interval 2`** together with the chunk-size sweep from sarathi-serve.md; accept it only if
   TTFT max stays under its bound, since it halves prefill rate (the paper's TTFT-for-TPOT trade made explicit).
4. **Host-RAM KV tier** (`--kv-offloading-size`, see vllm-pagedattention.md) as the single-GPU stand-in for DistServe's
   KV hand-off: keeps evicted books available to late siblings; expected gain: avoid cold re-prefills (each ≈ one D).
5. **Build the mini-simulator**: fit prefill ms/token and decode ms/step (vs batch size and context) from one A100 run,
   then replay the 60-request trace for candidate (chunk, interval, admission) settings before spending bench runs.

## Rule / risk check
- All items are scheduler/config/analysis changes; no model, weight, draft model or response cache. KV offload is a KV
  cache tier, not a response cache; it uses pinned host memory copies, not UVM, so the 24 GiB GPU cap is respected.
- Risk: decode-only steps (`--prefill-schedule-interval`) lengthen cold-book TTFT; the eval is per-request so one
  late book fails the run. Risk: M/D/1 estimates use local 3090 prefill rates — re-measure D on the A100 first.
