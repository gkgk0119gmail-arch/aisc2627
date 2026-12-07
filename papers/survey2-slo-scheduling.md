# Survey 2 — SLO-constrained scheduling: theory + LLM-serving papers 2023–2026

Scope: ideas we have **not** tried for "minimise makespan subject to per-request TTFT ≤ 10× cold-solo and
TPOT ≤ 10× solo, zero failures" on one GPU with chunked prefill (2176), prefix cache, host KV tier, MTP (~1.7 tok/step),
FCFS + cached-first admission, gated urgency (wait / cold tokens) and prefill every 2nd step (PSI 2).
Not repeated here: vLLM, Sarathi-Serve, Orca, DistServe, Marconi, SGLang, Preble, FastServe, CachedAttention, CacheGen,
InfiniGen, Hydragen (see their own notes).

Date of survey: 2026-12-07. Web access only; no GPU, no code run.

## Verification legend (applies to every claim below)

- **[D]** read directly by me (PDF pages or extracted text on disk).
- **[T]** full text fetched and read through the fetch tool's extraction model. Quotes are as returned by the tool;
  numbers are trustworthy enough to steer design but must be re-checked in the PDF before being cited outside.
- **[A]** abstract page only. **[S]** search-result snippet only (weakest).
- **[M]** standard result recalled from memory, not re-read in this session.
- **[I]** my inference for our system (not in any paper).
- Local numbers quoted from `../EXPERIMENTS.md` / `../DESIGN.md` are marked **[ours]**.

---

## 0. The problem restated in scheduling terms [I]

- One machine. A cold book is a job with release time r, processing time p = cold prefill time (known from the token
  count: est_solo ≈ 0.283·k + 0.00334·k² s locally [ours], so p_max/p_min ≈ 8 for 71k vs 260k tokens).
- Validity = max stretch constraint on the first token: (TTFT)/(solo cold TTFT) ≤ 10, i.e. a **deadline
  d = r + 10·p_solo** for the first token, i.e. a latest start LS = d − (own service time under current conditions).
  Cached siblings have the same d but service time < 1 s, so they have enormous slack.
- Objective = makespan. For a fixed amount of work, **any non-idling order has the same makespan**; order changes
  makespan only through (a) total work (cache misses, decode-only steps, per-step fixed cost), (b) the decode "tail"
  after the last prefill, (c) idle time, which is forced by arrivals when the server is under-loaded.
- Two regimes, and they need different levers:
  - **Under-loaded** (sample at 1×: 0.1082–0.1083 vs ceiling 60/554 = 0.1083 [ours]): makespan = last arrival + tail.
    Only the final busy period matters. Nothing in §2–§3 can raise the score here; they only buy margin.
  - **Backlogged** (1.5×–2×, S4, S5 [ours]): makespan = total work; validity is decided by the worst TTFT ratio, which
    is an ordering question (theory §1), and by prefill capacity (work reduction §3).

---

## 1. Scheduling theory (Q1, Q4)

### T1. Bender, Chakrabarti, Muthukrishnan — "Flow and stretch metrics for scheduling continuous job streams", SODA 1998
- URL: no open copy fetched (HAL/CORE mirrors of citing papers blocked). Facts below are from citing papers:
  Anand, Bringmann, Friedrich, Garg, Kumar, "Minimizing maximum (weighted) flow-time on related and unrelated
  machines", https://people.mpi-inf.mpg.de/~kbringma/paper/J2017ALGO-1.pdf **[D]** (intro + Table 1).
- Mechanism / results: stretch = flow time / processing time. On a single preemptive machine, online max-stretch has a
  lower bound Ω(P^{1/3}) on the competitive ratio (P = p_max/p_min) and an O(P^{1/2})-competitive algorithm
  (improved/simplified by Bender, Muthukrishnan, Rajaraman SODA 2002); lower bound later raised to Ω(P^{0.4}) by
  Chekuri–Moseley. **[D]** (Anand et al. state exactly this.)
- **[M]** (not re-read): the offline optimum is found by binary search on S + EDF with deadlines d_j = r_j + S·p_j;
  the online algorithm keeps an estimate S*_t of the offline optimum for the jobs seen so far and runs EDF with
  deadlines r_j + α·S*_t·p_j.
- Applicability [I]: with P ≈ 8, √P ≈ 2.8: the worst-case guarantee is weak but the *construction* is exactly what
  we need: (i) an oracle (binary search on S + preemptive EDF over a recorded trace) gives the lower bound on the
  worst TTFT ratio any order could reach; (ii) "EDF with deadline r + S·p, S = current feasible stretch" is a
  gate-free replacement of our hand gate (≥3 cold books): small S ⇒ order ≈ FCFS, large S ⇒ order ≈ shortest-first.

### T2. Chekuri, Moseley (and Im) — "Online scheduling to minimize the maximum delay factor", 2008 / ToC 2012
- URL: https://ar5iv.labs.arxiv.org/html/0807.1891 **[T]**
- Mechanism: delay factor = max_i (f_i − a_i)/(d_i − a_i); max stretch is the special case d_i = a_i + p_i (so our
  rule is "delay factor ≤ 10" with slack ∝ size). Without resource augmentation no online algorithm is
  Δ^{0.4}/2-competitive (unit-time requests, Δ = slack ratio). With (1+ε) speed, **SSF (shortest-slack-first: always run
  the unsatisfied request with the smallest d_i − a_i)** is O(1/ε)-competitive (Thm 2.3). EDF is mentioned as the
  offline feasibility test for a given set of deadlines.
- Results: purely theoretical.
- Applicability [I]: slack ∝ size here, so SSF = shortest-cold-book-first. It is the right *overload* fallback (when
  no order is feasible, shortest-first degrades most gracefully), but it is not the right rule while a feasible order
  exists (it ignores release times). Use it only as the tie-break / overload mode of the EDF rule.

### T3. Dutot, Saule, Srivastav, Trystram — "Online non-preemptive scheduling to optimize max stretch on a single machine", COCOON 2016
- URL: https://hal.univ-grenoble-alpes.fr/hal-01309052v1 (blocked; **[S]** only).
- Results [S]: any greedy (non-idling) non-preemptive algorithm is ≥ Δ-competitive for max-stretch; no non-preemptive
  online algorithm beats ((√5−1)/2)·Δ; their wait-deadline algorithm (deliberately delays long jobs) reaches
  1 + ((√5−1)/2)·Δ. Legrand/Su/Vivien: FCFS is Δ-competitive [S].
- Applicability [I]: the non-preemptive worst case is a long job started just before a short one arrives. With
  Δ ≈ 8 and a wait budget of 9·p_short, one blocking long book alone cannot violate a short book (8 < 9), but one
  long book + anything else in front can, and PSI/sibling overhead erodes the 9. This is the theoretical argument for
  pause-preemption (we have it: paused KV stays resident) rather than for inserted idle time.

### T4. Jackson's rule, Schrage / LDT heuristic, 1|r_j,q_j|C_max (delivery times = "tails")
- URL: Vakhania, "Variable Parameter Analysis for Scheduling One Machine", https://arxiv.org/pdf/2211.02107 (intro §1.2–1.3) **[D]**.
- Mechanism: each job needs the machine for p_j and then an additional delivery time q_j that **does not occupy the
  machine** ("the machine can process another job during the delivery of job j"); minimise max_j (c_j + q_j).
  Equivalent to 1|r_j|L_max with d_j = K − q_j. Jackson: with equal release times, sorting by largest q_j (= earliest
  due date) is optimal, O(n log n). Schrage's extension (among released jobs pick the largest q_j) is a
  2-approximation for the non-preemptive problem and **optimal for the preemptive one**; the non-preemptive problem
  is strongly NP-hard. Potts 3/2 and Hall–Shmoys 4/3 improvements [S].
- Applicability [I]: this is our tail problem exactly: prefill = body on the machine, decode = tail that rides for
  (almost) free on other steps. Two consequences:
  1. For a set of *already released* requests, EDD on first-token deadlines is the optimal non-preemptive order for
     max lateness; "wait/size" (HRRN) is not. Counter-example: A (p=100, waited 50, ratio 0.5), B (p=10, waited 4,
     ratio 0.4). HRRN starts A; B then waits 104 > 9·10 ⇒ violation. EDD starts B (deadline in 86), A starts after 10
     with 840 of slack left ⇒ both fine.
  2. For the final busy period, "largest remaining decode first" (summary's prefill before short-answer prefills)
     minimises the last completion. FCFS already does this when the summary is the book's first arrival; it is *not*
     what cached-first admission does when siblings of other books are still queued in front of the last cold book.

### T5. Preemptive EDF optimality [M]
- Horn 1974 / Dertouzos 1974: on one machine with release times, preemptive EDF finds a feasible schedule whenever one
  exists (1|r_j, pmtn|L_max). Preemptions happen only at arrivals, so ≤ one per arriving job. Non-preemptive EDF is
  optimal only among non-idling policies for restricted task models (Jeffay–Stanat–Martel 1991).
- Applicability [I]: "pause" preemption is free of recompute here (KV stays in the pool or goes to the host tier,
  reload 0.13 s [ours]), so preemptive EDF is implementable at chunk boundaries. Memory is the only cost: allow at
  most one paused cold prefill, and only when paused prefix + newcomer fit the pool (or the paused prefix is offloaded).

### T6. HRRN vs SRPT vs EDF — summary [M]+[I]
- SRPT: 2-competitive for *average* stretch (Bender et al. 2002 abstract, https://www.khoury.northeastern.edu/home/rraj/Pubs/stretch.html **[A]**),
  unbounded for max stretch (starves long jobs).
- HRRN (our "urgency = wait/size", identical up to +1): non-preemptive, greedy on *current* stretch. No max-stretch
  guarantee found in the literature [S]; as a greedy non-preemptive rule it inherits the ≥ Δ lower bound (T3).
  It is blind to the *future* damage of starting a long job (counter-example in T4).
- EDF with d = r + S·p: optimal for feasibility at stretch S (preemptive), optimal for a released set
  (non-preemptive, Jackson). Under hard overload EDF collapses (domino effect; Niyama measures "violation rates spike
  to almost 100 %" **[T]**) and shortest-first is the graceful fallback (T2).
- ICLR 2025 "Competitive Fair Scheduling with Predictions" (max-stretch with predicted sizes),
  https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2025/competitive_fair_scheduling_with_predictions__a5b27224.txt **[T]**:
  FIFO is O(P)-competitive; a two-class "relaxed greedy" rule (short jobs judged by (t−r)/α, long jobs by (t−r)/p_max,
  α = geometric mean of sizes) is O(√P) and beats Bender's GWR and round-robin on Google/Azure/Alibaba traces
  (figures only, no numbers in text). Applicability: confirms that plain wait/size is not the best-known online rule;
  the winning rules all use a *global* stretch estimate rather than each job's own ratio.

### T7. Answer to Q1 in one paragraph [I]
For our constraint the best-supported simple policy is **EDF on first-token deadlines d = r + 10·σ·p_solo with a
look-ahead feasibility test, pause-preemption at arrivals when the test fails, and shortest-first as overload mode**.
While the efficiency order (cached-first, FCFS) passes the feasibility test, keep it (same makespan, no TPOT side
effects at 1×). "wait/size" is a reasonable heuristic for *balancing* stretch but is provably wrong in the
long-job-first case and needs a load gate, which the EDF form does not.

---

## 2. LLM-serving papers: SLO-aware scheduling, deadlines, pacing (Q2)

### L1. SLOs-Serve (Chen, Jia, Khan, Krishnamurthy, Gibbons; arXiv 2504.08784)
- URL: https://arxiv.org/html/2504.08784v1 **[T]**
- Mechanism: DP over requests sorted by prefill deadline; state (i, memory, prefill budget, #accepted per TPOT tier).
  A batch is a list of (request, Prefill|Decode, #tokens). The tightest running TPOT sets the batch interval; decode
  tokens are allocated EDF with per-token deadlines advancing by the request's TPOT; **whatever is left of the
  interval becomes prefill budget**. Batch-time model: T = max_l(k1·#Tokens + k2·#SpecStep + b) (roofline, R² 0.82–0.93).
  Speculation length chosen per TPOT tier with Acc(sl) = (1−α^sl)/(1−α). Unattainable requests are deferred/declined.
- Results: 2.2× geo-mean capacity vs best of vLLM/Sarathi, 2.4× vs DistServe; ablation: adaptive speculation 1.66×,
  burst-resilient 1.34×; scheduling call < 10 ms.
- Applicability: the "decode needs only its TPOT, the rest of the interval is prefill" accounting is the right model
  for us; the DP and the decline path are not (queue ≤ 16, no rejects allowed). Speculation-length adaptation is
  closed for us: MTP k=2 is only −8 % solo TPOT, k=3 is no gain [ours].

### L2. Niyama → QoServe (Goel et al., MSR India; arXiv 2503.22562)
- URL: https://arxiv.org/html/2503.22562v1 **[T]**
- Mechanism: per-token deadlines D_n = arrival + SLO_TTFT + (n−1)·SLO_TBT (cumulative: early tokens bank slack).
  **Dynamic chunking**: each iteration choose the largest prefill chunk whose predicted batch latency (random forest on
  Vidur profiles) fits the minimum slack of running decodes. Priority = arrival + SLO_TTFT + α·remaining_prefill
  (EDF↔SRPF interpolation). Eager relegation of hopeless requests; decodes are never preempted.
- Results: +32 % capacity vs siloed deployment; dynamic chunking alone +20 % throughput; relegation +9 %;
  1.5–2.4× goodput vs Sarathi-FCFS; EDF "cannot gracefully degrade at high loads", SRPF "violate SLOs of majority of
  long jobs even at a low load".
- Applicability [I]: (a) with SLO_TTFT ∝ p, Niyama's hybrid priority r + 10p + αp is just EDF at a larger stretch —
  no new knob for us. (b) Dynamic chunking = slack-driven step sizing; our step sizes are quantised to Mamba blocks
  {0, 1088, 2176, 3264}, so the usable part is the binary decision "decode-only step or chunk step" driven by slack
  instead of a fixed 1:1 cadence. (c) Cumulative deadlines fit our metric (TPOT is a per-request mean).

### L3. SLOWeave — "Deadline-Aware Adaptive Prefill Chunking" (Song et al.; arXiv 2609.07883, Sept 2026)
- URL: https://arxiv.org/html/2609.07883 **[T]**
- Mechanism: chunk c* = largest c with T(|active decodes|, c) ≤ earliest remaining decode slack (binary search over a
  monotone cost table indexed by decode batch, cached context, chunk; P50/P99 profiles). No decode active ⇒ maximum
  chunk; nothing fits ⇒ decode-only iteration. Deadline is *per token from the previous token* (no slack banking).
- Results: simulator, TPOT 25 ms: +39 % goodput (mixed), +38 % (long context) vs best fixed chunk; at 10 ms 3.3× / 2.4×;
  at 50 ms tied with full prefill. GPU (A100, 8B): 67.1 vs 52.7 goodput vs fixed-1024.
- Applicability: gains come from tight TPOT targets (≤ 2–3× a decode step). Ours is loose (10×), where the paper
  itself shows parity with large fixed chunks. Confirms the direction, predicts small gain here.

### L4. VelServe (Datta et al.; arXiv 2611.18392, Nov 2026)
- URL: https://arxiv.org/html/2611.18392 **[T]** (first 100k chars)
- Mechanism: (1) per-step prefill budget N* = max{N : t̂(N) + Q ≤ S_D − δ} where Q is a rank statistic of the
  scheduler's **own recent prediction residuals** (tail-calibrated margin; grew from 2.3 ms to ~50 ms under load).
  (2) TTFT SLO defined as **max(1 s, κ·t_solo(P))** — the same shape as our rule (κ = 3 there, 10 here) — and under
  that SLO they serve the **shortest waiting prompt first**: long prompts have slack proportional to their own size.
  Stated limit: long prompts still meet their deadline only if shorter requests use ≤ 1 − 1/κ of prefill capacity.
  Step model: t = a + c_p·p + c_d·b + g·Σ C_i·k_i (Huber regression on the last 8k iterations).
- Results: 2.4–2.9× SLO goodput vs strongest baseline (Medha) on Qwen3-8B; Niyama-style cumulative deadlines measured
  12.4 % late steps; ablation: shortest-first alone "barely helps", budget alone ≤ 66 %, both > 90 %.
- Applicability [I]: (a) independent confirmation that with TTFT ∝ solo prefill time the order should be
  size-ascending under pressure; with κ = 10 the starvation bound is 90 % of capacity. (b) Their jitter critique
  targets P99 *per-gap* TBT; our TPOT is a per-request mean, so cumulative deadlines are legitimate — but the
  tail-calibrated margin Q is worth copying for 4–6-token answers, where one gap is a third of the metric.

### L5. FairBatching (Lyu, Liu, Wu, Chen; arXiv 2510.14392)
- URL: https://arxiv.org/html/2510.14392v1 **[T]**
- Mechanism: critique of stall-free batching: decodes run far ahead of need ("at least 1,000 tokens ahead of the TPOT
  target") while prefills miss TTFT. Per-token deadline arrival + ttft_slo + j·tpot_slo; slack = deadline − now;
  **time budget** per batch = max(min slack, min TPOT SLO) − a; decodes classed urgent / non-urgent and non-urgent
  ones are **left out** of the batch. Step model batch_time = a + b·new_tokens + c·total_context (±1.3 % vs ±5.2 %
  for a token-count budget). Prefill Admission Budget for cluster routing.
- Results: P99 TTFT up to 2.29× lower; +20.0 % single-node goodput; gain vanishes (−0.4 %) when the TTFT SLO is loose.
- Applicability [I]: skipping a decode saves nothing for us (riding decodes are free, a decode-only step costs the
  same for 1 or 8). The transferable parts are the slack ledger, the **time-based instead of token-based budget**, and
  the 3-term step model for the offline simulator. Token-based budgeting matters for us concretely: a sibling's
  ~300-token suffix sharing a 2176-token budget with a cold chunk may trim the cold chunk to one 1088 block
  (same class as the `_mamba_block_aligned_split` finding [ours]) — to be checked in step logs.

### L6. EcoServe (Du et al., OSDI 2026)
- URL: https://www.usenix.org/system/files/osdi26-du.pdf **[D]** (abstract, §3.1 passages)
- Mechanism: "temporal disaggregation": within one instance, long prefill phases and long decode phases alternate;
  decode running faster than its TPOT accumulates **"saved TPOT"**, which is then "leveraged to interrupt decodes for
  prefills without violating TPOT"; slack is estimated over short intervals, not the whole response. Several instances
  are cyclically activated so one is always in a prefill phase.
- Results: goodput 1.96–2.51× vs vLLM/Sarathi/DistServe/Mooncake on 32×L20 (30B/70B models).
- Applicability [I]: the saved-TPOT ledger is the same idea as L2/L5. Phase separation itself is wrong for our cost
  model (it replaces free riding tokens with paid decode-only steps) and needs ≥ 2 instances to protect TTFT.

### L7. TaiChi — "Prefill-Decode Aggregation or Disaggregation?" (arXiv 2508.01989)
- URL: https://arxiv.org/html/2508.01989 **[T]**
- Mechanism / measurement: TPOT is linear in "interference intensity" = prefill tokens computed during a decode per
  output token: TPOT ≈ 44 ms + 0.2 ms × intensity (R² 0.99); 100 ms TPOT ⇒ ≤ 273.77 prefill tokens per output token.
  Policy: requests with the longest output so far have the most TPOT slack and are moved to prefill-heavy instances;
  moved back at α = 0.96 of the SLO.
- Results: +9–47 % goodput vs aggregation, +29–77 % vs disaggregation.
- Applicability [I]: gives a one-line budget rule: prefill tokens per output token ≤ (10·TPOT_solo − t_dec)/cost per
  prefill token. For us: summary limit 561 ms/token [ours] ⇒ at most ~(0.56 s × prefill rate) cold tokens per summary
  token. The "longest output so far has the most slack" observation is the argument for letting summaries, not short
  answers, absorb chunk steps.

### L8. SCORPIO (arXiv 2505.23022)
- URL: https://arxiv.org/html/2505.23022v1 **[T]**
- Mechanism: TTFT guard = least-deadline-first + reject unattainable; TPOT guard = credit-based batching (a request
  earns credit TRP = min TPOT SLO / own TPOT SLO per step and is batched when credit ≥ 1, so loose requests skip
  iterations) + virtual-batch-size admission.
- Results: up to 14.4× goodput at QPS 15; no isolated number for credit batching.
- Applicability: rejection is illegal for us; skipping decodes saves nothing (see L5). Not useful.

### L9. Tempo / JITServe (arXiv 2504.20068)
- URL: https://arxiv.org/html/2504.20068v1 **[T]**
- Mechanism: give each request "just enough serving bandwidth" = (upper bound of response length, from a quantile
  regression forest) / (deadline); priority = service gain / remaining time; preemption only every ~20 decode steps
  and only if gain > KV swap cost.
- Results: 1.3–8.3× service gain, 4.0–10.3× SLO goodput vs vLLM; throughput 96–98 % of Sarathi.
- Applicability [I]: we know output length classes from the request kind (≈900 / ≈30 / ≈5 tokens), so "required
  bandwidth" is computable without a predictor: steps needed = (n−1)/1.7, time allowed = (n−1)·10·TPOT_solo.

### L10. Andes (arXiv 2404.16283) and TokenFlow (arXiv 2510.02758, EuroSys 2026)
- URLs: https://arxiv.org/abs/2404.16283 **[S]**, https://arxiv.org/html/2510.02758v1 **[T]**
- Mechanism: QoE measured against a user consumption rate; tokens generated faster than consumption sit in a client
  buffer, so the server may preempt requests with full buffers (Andes), prioritise by buffer occupancy with utility
  v·t − γ·e^{−buffer} and **write-through KV sync to host memory during compute** so that preemption costs only the
  un-synced delta (TokenFlow; separate CUDA streams for compute/load/evict).
- Results: Andes up to 4.7× QoE; TokenFlow up to 82.5 % higher effective throughput, P99 TTFT −80.2 %, scheduler
  overhead 0.07 → 0.4 ms; no decode-time-vs-batch measurements.
- Applicability [I]: our metric has no consumption rate, so buffer-based pacing does not apply. Write-through sync is
  relevant only as the implementation of cheap pause-preemption (a paused book's prefix already on host = free pool).

### L11. PrefillOnly (Du et al., SOSP 2025; arXiv 2505.07203)
- URL: https://arxiv.org/html/2505.07203v1 **[T]**
- Mechanism: JCT proxy = cache-miss tokens (Pearson 0.987 with real JCT); **re-calibrate every waiting request's JCT
  before each scheduling decision** so requests that became cache hits jump ahead; score = JCT − λ·queue time
  (λ = 500); chunked prefill costs 14 % throughput at 20k input / chunk 512; hybrid prefilling (chunk MLP, not attention).
- Results: 1.4–4.0× QPS at equal latency.
- Applicability: continuous re-calibration is what cache-aware admission already does. JCT − λ·wait is an additive
  aging rule; EDF on r + S·p is the same idea with the constant derived from the SLO instead of tuned.

### L12. FlowPrefill (arXiv 2602.16603)
- URL: https://arxiv.org/html/2602.16603v1 **[T]**
- Mechanism: operator-level cooperative preemption of a running prefill (check a flag after each operator; state kept
  in an execution pool), event-driven scheduling only at arrivals/completions, priority = sgn(slack)/deadline with
  slack = deadline − now − predicted TTFT, batching prefills only if the head's slack covers the batch.
- Results: up to 5.6× goodput vs DistServe; blocking < 4.5 ms.
- Applicability: a chunk boundary every ~0.5–1.5 s is already fine against budgets of 100+ s; operator-level
  preemption is unnecessary. The slack definition (deadline − now − predicted own service time) is the one to use.
  Their demotion of negative-slack requests is wrong for a zero-violation rule.

### L13. P-PAS (arXiv 2608.15171), HyGen (arXiv 2501.14808), PolyServe (arXiv 2507.17769), QLM (arXiv 2407.00047),
###      AdaServe (arXiv 2501.12162), Apt-Serve (arXiv 2504.07494), SLO-aware SA scheduler (arXiv 2504.14966), DiSCo (arXiv 2502.11417), HAServe (arXiv 2605.08581)
- P-PAS **[A]** https://arxiv.org/abs/2608.15171: best vLLM max-batched-tokens depends on pressure (large when idle,
  small when several prefills compete with decodes); adaptive budget gives only 3.0–3.1 % mean latency gain over the
  best static value. → an honest upper bound for "adaptive chunk size" on long-context/short-output workloads.
- HyGen **[T]** https://arxiv.org/html/2501.14808v4: step latency = linear regression on (S_p, S_d, S_p², N_p, N_d),
  MAPE 1.07–1.78 %; offline requests ordered by prefix-tree DFS ("up to 4×" offline throughput in simulation).
  → predictor form; DFS order is our cached-first.
- PolyServe **[T]** https://arxiv.org/html/2507.17769v1: token i must be out by TTFT + i·TPOT, "before the deadline,
  providers may schedule token generation freely"; mixing tight and loose TPOT in one batch wastes capacity.
  → supports cumulative deadlines; multi-server binning irrelevant.
- QLM **[A]**: waiting-time estimator + queue reordering/eviction; +40–90 % SLO attainment. Nothing new for one GPU.
- AdaServe **[T]** https://arxiv.org/html/2501.12162v2: per-request minimum accepted tokens A(r) = (l + t_spec)/TPOT − o;
  verification "typically incurs minimal additional latency compared to a standard decoding iteration". → closed for
  us (MTP depth measured [ours]).
- Apt-Serve **[S]**: hidden-state cache halves cache memory at extra compute. Not applicable (hybrid model state).
- SA scheduler **[T]** https://arxiv.org/html/2504.14966v2: simulated annealing over order × batching; ≤ 1 % worse than
  exhaustive search, ~1 ms. → for ≤ 16 queued requests exhaustive/EDD is enough.
- DiSCo **[S]**: device/server migration. Not applicable.
- HAServe **[A]**: joint admission + KV retention; "service order affects latency even when total computation is the
  same". P99 TTFT 1.14–5.90×, throughput 1.08–1.44×. Supports order-as-TTFT-lever, no mechanism detail read.

---

## 3. Total-work reduction and decode batching (Q3)

### W1. Splitwise (arXiv 2311.18677) — characterisation
- URL: https://arxiv.org/html/2311.18677 **[T]**
- Measured: prompt phase is compute-bound, throughput stops improving after ~2048 prompt tokens; token phase is
  memory-bound, batching it "yields high throughput without any downside", "very little impact on TBT as the batch
  size grows", "only 2×" at batch 64; mixed batches: "token phases scheduled with prompt phases will experience a
  longer runtime"; token phase tolerates a 50 % power cap with almost no latency impact.
- Applicability: literature support for our cost model (decode-only step ≈ batch-independent up to tens of requests).

### W2. "Mind the Memory Gap" (arXiv 2503.08311) and SLIM (arXiv 2607.29575)
- URLs: https://arxiv.org/html/2503.08311v2 **[T]**, https://arxiv.org/abs/2607.29575 **[A]**
- Measured (OPT-1.3B/2.7B, contexts ≤ 2048): step time "nearly constant until the batch size exceeds 32"; 225 tok/s at
  batch 1 → 7,607 tok/s at batch 256 (33.8×, not 256×); at small batch matmul ≈ 50 % and attention ≈ 5 % of time, at
  batch 512 attention > 40 % because of DRAM-bandwidth saturation on KV reads. SLIM: saturation is driven by total
  active **context length**, not batch count.
- Applicability [I]: the flat regime ends when Σ context of the decoding requests makes KV reads comparable to the
  weight pass. We have only 8 attention layers and 16 KiB/token FP8 KV [ours]: 6 decoders × 200k tokens ≈ 18 GiB of
  KV read per step if nothing is shared, vs ~15 GiB of weights. Same-book siblings share the prefix physically but
  attention kernels still read it per request unless Hydragen-style sharing is active. So "batch 1 ≈ batch 8" should
  be re-checked specifically for 6 same-book decoders at 200k+ context before any convoy logic relies on it.

### W3. BlendServe (ASPLOS 2026; arXiv 2411.16102) and NanoFlow (OSDI 2025; arXiv 2408.12757)
- URLs: https://arxiv.org/html/2411.16102v1 **[T]**, https://arxiv.org/abs/2408.12757 **[S]**
- Mechanism: offline (makespan-like) setting. Compute density ρ(r) = compute time / memory-bound time per request;
  ideal time with perfect overlap T = max((1 − s)·T_comp, T_mem); a prefix tree sorted by density is scanned from both
  ends so every batch mixes compute-heavy (prefill) and memory-heavy (decode) requests while keeping > 97 % of the
  optimal prefix sharing. Overlap is executed with NanoFlow's operator-level nano-batches.
- Results: up to 1.44× vs vLLM/SGLang, +20.84 % vs NanoFlow-DFS, 86.55 % of the ideal bound.
- Applicability [I]: this is the literature form of "decode rides on prefill". The bound applies directly:
  T_mem (all decode-only work if it ran alone) = ~530 steps per book-summary if summaries never overlapped;
  T_comp = total prefill. We are deep in the T_comp-dominated regime, so the ideal makespan is T_comp and the only
  waste is decode-only steps. See §4.2 for how small that waste already is.

### W4. TetriInfer (arXiv 2401.11181) [S], Sarathi (own note), DistServe (own note)
- Prefill–decode interference numbers: decode step up to 5× slower when co-running with prefill [S]. Consistent with
  ours ("a short answer decoding next to a cold chunk inherits the chunk's step time" [ours]).

### W5. No paper found on "decode convoys" / deliberately delaying first tokens to align decodes [S]
- Searches for decode-only-iteration waste, piggybacking decode on long-context prefill, first-token holding returned
  only L5/L6/L7/L12. The closest are EcoServe's phases (L6) and BlendServe's overlap (W3). The idea is evaluated
  analytically in §4.2 instead.

---

## 4. Synthesis for our system [I]

### 4.1 Step-cost model to fit before simulating anything
t_step = a + b·(new prefill tokens) + c·Σ(context × new tokens) + d·(#decoders) + e·Σ(decoder context)
(FairBatching: a + b·new + c·context, ±1.3 %; VelServe: adds per-decoder and context-offset terms, Huber fit on the
last 8k steps; HyGen: MAPE 1–2 % with a quadratic prefill term). Fit it on existing step logs; keep the residual
distribution (VelServe's Q) as the safety margin.

### 4.2 How much total work is left in decode scheduling? (formulas)
Notation: T_c = chunk-carrying step, T_d = decode-only step, m ≈ 1.7 tokens/step, L = 10·TPOT_solo of the request,
σ = safety factor, n = output tokens. Assumption to confirm: TPOT = (t_last − t_first)/(n − 1).
- A request needs s = (n−1)/m steps within (n−1)·σ·L. If a fraction f of them are chunk steps:
  f·T_c + (1−f)·T_d ≤ m·σ·L ⇒ **f* = min(1, (m·σ·L − T_d)/(T_c − T_d))**. PSI 2 is f = 0.5 open-loop.
- Decode-only share of wall time = (1−f)·T_d / (f·T_c + (1−f)·T_d).
- Indicative local numbers [ours]: T_c ≈ 1.2–1.6 s (2176 tokens at 1.3–1.9k tok/s), T_d ≈ 0.06–0.07 s,
  L = 0.56 s (summary), 0.73 s (next), 1.7 s (blank).
  - summary, σ = 0.85: f* ≈ 0.56 → PSI 2 is already near the limit; decode-only share 4.8 % → ~3.6 %.
  - next (20–50 tokens): f* ≈ 0.74. blank (4–6 tokens): f* = 1 (three gaps may contain 3 full chunk steps).
- In sustained backlog a summary is always decoding (530 steps ≈ 265 chunks ≈ 4–5 books of prefill), so 4–5
  summaries overlap and share the same decode-only steps. Cost per book ≈ (chunks per book ≈ 55) × T_d ≈ 4 s ≈ 5 %.
- **Conclusion: a slack-driven cadence can recover ~1–2 % of prefill capacity in backlog, not more.** Its real value
  is closed-loop safety (the 948 ms blank-TPOT spike in the shuffled order [ours] becomes a controlled quantity).
- **Decode convoys** (hold K summaries' first tokens, then one decode-only burst of ~530 steps): cost per book
  530·T_d/K vs ~55·T_d when riding ⇒ break-even at K ≈ 10 books, with K books' KV pinned and first tokens delayed by
  K−1 prefills. Rejected. Sibling convoys (5 short answers of one book in one burst) already happen naturally,
  because siblings arrive during their book's cold prefill and are released together when it ends.

### 4.3 What the literature says about our two hand rules
- "urgency = wait / cold tokens, gated at ≥ 3 cold books": replace by EDF on r + S·p with a feasibility test
  (T1, T4, T5, L4, L12). The gate becomes unnecessary because the efficiency order is kept whenever it is feasible.
- "prefill every 2nd step while anything decodes": replace by a slack ledger with cumulative per-token deadlines
  (L2, L5, L6, PolyServe) and a tail-calibrated margin (L4). Expect small capacity gain, large robustness gain.

### 4.4 Tail (Q4)
- Only literature that matches: T4 (delivery times). No LLM-serving paper optimises the finishing time of a finite
  run [S]. Rule: in the final busy period, body with the largest decode tail first; siblings ride on the last
  summary's decode steps.
- Score sensitivity at the sample: 60/554 = 0.10830; each extra second of tail costs ≈ 0.0002, so 0.5 s ≈ one unit
  in the 4th decimal. Current tail on the sample ≈ 1 s (dur 1663 vs 1662 at 3× time scale [ours]) → nothing to gain
  on this trace; the rule only protects against seeds where the last cold book arrives within its own prefill time
  of the end.

### 4.5 Ranked proposals (detail in the hand-back report; all effects are estimates, none measured)
1. **EDF + look-ahead feasibility test for admission**, replacing gated wait/size. Keep cached-first/FCFS while the
   simulated queue meets every first-token deadline d = r + 10·σ·p_solo; otherwise EDD order on d; shortest-first if
   even EDD fails. First step: offline oracle (bisection on S + preemptive EDF) per recorded trace.
2. **Pause-preemption at arrivals when the test fails** (preemptive EDF, at most one paused cold book).
3. **Slack ledger instead of PSI 2**: decode-only step iff some decoder's cumulative-deadline slack < predicted next
   chunk step + residual margin. ~1–2 % capacity in backlog, bounded TPOT in any order.
4. **Time-based step budget / sibling suffix in the light slot** — only if step logs show a cold chunk trimmed to
   1088 when a sibling suffix shares its token budget.
5. **Endgame rule (largest decode tail first)** for the final busy period.

### 4.6 Ideas rejected (one line each)
- Summary decode convoys — break-even ≈ 10 books (§4.2).
- Temporal disaggregation (EcoServe phases) — converts free riding tokens into paid decode-only steps.
- Skipping/deferring individual decodes (FairBatching, SCORPIO credits) — a skipped rider saves nothing here.
- Client-buffer pacing (Andes, TokenFlow) — metric has no consumption rate.
- Pure SRPT/SJF — starves long books; only the overload fallback.
- Two cold books prefilling concurrently — compute-bound, no throughput, both TTFTs worse.
- DP / simulated annealing over orders (SLOs-Serve, 2504.14966) — queue ≤ 16, EDD + brute force is exact.
- Operator-level preemption (FlowPrefill) — chunk boundaries are fine against 100+ s budgets.
- Admission rejection / relegation (Niyama, SCORPIO, FairBatching-PAB) — zero failures required.
- Larger chunks under a ledger — measured −4 % TTFT at 2× for 3264 [ours]; P-PAS reports 3 % for adaptive budgets.
- Deeper MTP speculation by slack (AdaServe, SLOs-Serve) — k=2 −8 %, k=3 no gain [ours].
- Intra-GPU PD multiplexing / nano-batching (MuxWise, NanoFlow) — engine rewrite; riding already captures the overlap.
- Inserted idle time before long jobs (Dutot et al.) — pause-preemption dominates it when paused KV is retained.
