# Survey 3 — systems: competitions, engine release notes, GDN kernels, exact compute tricks, HTTP robustness

Written 2026-12-08. Web search + reading only; nothing here was run. Scope: directions NOT already in cand7
(FP8 KV, prefix cache + host offload, MTP k=1, 2176-token chunks, dequant-once BF16 attention, DCE, tokenization
reuse, admission ordering, keep-alive 3600) and not already covered by `survey2-prefill-compute.md` /
`survey2-slo-scheduling.md`.

## Evidence tags

- **[R]** page fetched and read through an automated page reader (it summarises; re-open the source before quoting a
  number in a report).
- **[S]** search-result snippet only.
- **[L]** read from our own files (EXPERIMENTS.md, DESIGN.md, the official `bench.py`).
- **[M]** from memory, not re-read in this pass. Verify before relying on it.
- **[I]** my inference or arithmetic. Not from any source.

## Plain conclusion

**Nothing was found that has published evidence of a >5 % exact gain in this exact setting.** No public write-up of
a comparable single-GPU serving contest exists that goes beyond engine tuning (section 6). The engine work of 2026 on
Qwen3.5 targets Hopper/Blackwell kernels, multi-GPU disaggregation and decode, not long-context prefill on sm80.

What is left are six candidates whose gain is my estimate, not a measured number. Only the first has a plausible
path above 5 %, and only under sustained overload:

| # | idea | est. gain | effort | exactness |
|---|---|---|---|---|
| 1 | Deeper MTP drafting (k = 2–3) made cheap by a shortlist draft head | TPOT −25 %; QPS +3–7 % in overload, 0 otherwise | medium | exact (greedy-verified) |
| 2 | A100 GEMM wave/tile quantization check → chunk row count | 0–10 % of GEMM time, unknown until measured | low (needs 1–2 h on an A100) | exact math, rounding may change |
| 3 | Sub-block (divergence-point) GDN checkpoint for siblings | 2–3 % of prefill compute; sibling TTFT 2–3× lower | medium–high | exact |
| 4 | Windowed KV for the MTP layer | +12.5 % KV capacity, 2–3 % prefill | medium | exact output; acceptance at risk |
| 5 | In-process co-execution of decode beside prefill (second stream / green contexts) | ≤ 5 % (3090), maybe ≤ 10 % (A100) | high | exact |
| 6 | sm80 GDN kernel rewrite (FlashQLA algebra + fusion) | ≤ 2–5 % on A100 | high | exact math |

One caveat on the brief that changes the ranking of item 6: see 2.1.

---

## 1. Ranked ideas

### 1.1 Deeper MTP drafting with a shortlist draft head

- **Sources.** FR-Spec, ACL 2025: https://arxiv.org/html/2502.14856v1 **[R]**. VocabTrim:
  https://arxiv.org/abs/2506.22694 **[S]**. SGLang hybrid-model post (MTP depth numbers):
  https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/ **[R]**. vLLM Qwen3.5 recipe:
  https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html **[R]**. vLLM v0.34 notes
  (`draft_lm_head_quantization` #64368, batch-sharded draft logits #63554):
  https://newreleases.io/project/github/vllm-project/vllm/release/v0.34.0 **[R]**.
- **What it is.** Two changes that only touch the draft side. (a) The MTP head computes draft logits over a row subset
  of the LM head (frequent tokens ∪ the tokens present in the request's own prompt) instead of all 248,320 rows.
  (b) With drafts that cheap, run the 1-layer MTP head recursively for 2–3 draft tokens instead of 1. The target model
  still verifies every token greedily over the full vocabulary.
- **Evidence.**
  - FR-Spec [R]: LM head = 49 % of draft time in EAGLE-2 (62 % with softmax). Truncating the draft vocabulary of
    Llama-3-8B from 128k to 32k keeps 93.3 % of acceptance length on average, **95.4 % on summarization**
    (3.68 → 3.51); +11.5 % tok/s over EAGLE-2. Verification uses the full vocabulary. The paper shows no
    token-identical proof, only comparable task scores.
  - SGLang, Qwen3-Next-80B, batch 1 [R]: accept length 2.709 with a 2-token MTP window, 3.413 with 3 tokens;
    257 → 307 tok/s (+19 %).
  - vLLM recipe [R]: suggests `num_speculative_tokens` 1–5 for Qwen3.5 MTP. One forum report of an error at 2 on
    27B-FP8 in March 2026 [S]: https://discuss.vllm.ai/t/qwen3-5-27b-fp8-speculative-decoding/2447
  - Ours [L]: step = forward 47.5 ms + sample/propose 9–12 ms, of which MTP propose 5–6 ms; acceptance 0.71–0.73 on
    summaries (1.7 tokens/step).
- **Why it could matter here [I].** MTP propose reads the MTP layer (0.46 GiB) plus a 1.9 GiB LM head: 2.36 GiB at
  the in-server ~420 GB/s is 5.6 ms, which matches the measured 5–6 ms. A 32k-row shortlist is 0.25 GiB, so one draft
  costs ~1.7 ms instead of ~5.6 ms.
  - k = 1 + shortlist: step −3.9 ms (−6.7 %), acceptance −0…5 % → about break-even.
  - k = 2 + shortlist: tokens/step ≈ 1 + 0.72 + 0.72·0.65 ≈ 2.19 at a step ≈ 2 ms shorter than today → ≈ +30 % tok/s.
  - k = 3 + shortlist: ≈ 2.47 tokens/step at about today's step time → ≈ +40 % tok/s.
  - The conditional acceptances 0.65 / 0.6 are assumptions; the 9B model's k = 1 acceptance (0.72) is lower than the
    80B model's, so measure before building the shortlist.
- **Effect on the ranking metric [I].** Decode is not the throughput bottleneck, so the gain is indirect:
  1. Summaries release their book's KV sooner. The S2 run lost ≈ 185 s of 1144 s (16 %) to cold books waiting for a
     summary to finish [L]; 25 % fewer decode steps recovers up to ~4 % if the waits scale with remaining decode.
  2. Larger m in `f* = (m·σ·L − T_d)/(T_c − T_d)` (survey2-slo §4.2): summary f* 0.56 → ≈ 0.8 at m = 2.4, so the
     decode-only share falls from ~4.8 % to ~1.5 %.
  - Together: **+3–7 % QPS under sustained overload, 0 when the server keeps up; worst TPOT ratio ≈ 5.5× → ≈ 4.3×.**
- **Effort.** Medium. Cheapest first step: run `num_speculative_tokens` 2 and 3 as shipped and log acceptance per
  position and step time. Only then build the shortlist (row gather of `lm_head` at request start; map back to full
  ids). Our DCE / BF16-attention patches assume one draft row; re-check them.
- **Exactness / rules.** Outputs stay greedy-verified. Batch shapes change, so summaries can drift by BF16 rounding
  exactly as they already do between scenarios [L]. Rule status: the head and the rows are the checkpoint's own; a
  frequency list from public data falls under the "calibration file" answer, and a prompt-derived list needs no file.
  Not asked explicitly — worth one line to the organizers.

### 1.2 A100 wave / tile quantization of the prefill GEMMs

- **Source.** NVIDIA "Matrix Multiplication Background" guide:
  https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html **[R]**.
- **What the source says [R].** cuBLAS GEMM thread blocks compute fixed tiles (the guide's example is 256×128; "on
  A100, a 256×128 tile runs exactly one tile per SM", 108 SMs). *Tile quantization*: a partly filled tile costs a full
  tile. *Wave quantization*: tiles are executed in waves of 108; with M = 2304, K = 4096, going from N = 1536 (108
  tiles) to N = 1544 (117 tiles) roughly **halves GFLOPS**. The guide also says cuBLAS "would select narrower tiles"
  in practice to soften this, and that A100 efficiency is best at multiples of 64 elements.
- **Why it could matter here [I].** Our profile names the kernel "cutlass bf16 256×128" [L]. For `F.linear` on
  row-major tensors PyTorch calls GEMM with m = out_features and n = rows [M], so the 128-wide tile dimension runs
  along the token rows. Idealized tile counts on 108 SMs (percentage = idle SM slots as a share of all wave slots):

  | rows per step | col tiles | out = 4096 | out = 12288 | out = 24576 |
  |---|---|---|---|---|
  | 1088 (mixed steps) | 8.5 → 9 (5.9 % tile waste) | 144 tiles, 1.33 → 2 waves (**33 % idle**) | 432 = 4 waves (0) | 864 = 8 waves (0) |
  | 2176 | 17 | 272, 2.52 → 3 (16 %) | 816, 7.56 → 8 (5.6 %) | 1632, 15.1 → 16 (5.6 %) |
  | 3264 | 25.5 → 26 (2 %) | 416, 3.85 → 4 (3.7 %) | 1248, 11.56 → 12 (3.7 %) | 2496, 23.1 → 24 (3.7 %) |
  | 4352 | 34 | 544, 5.04 → 6 (16 %) | 1632, 15.1 → 16 (5.6 %) | 3264, 30.2 → 31 (2.5 %) |

  This is the worst case; the real loss depends on cuBLAS's heuristic and on the model's actual projection widths
  (I assumed 4096 / 12288 / 24576). The 3090 has 82 SMs, so "2176 is best" measured locally does not transfer.
- **Gain.** Unknown: 0–10 % of GEMM time (GEMMs ≈ 80 % of prefill if 2.1 is right [I]). **Effort.** Low, but it needs an A100: sweep
  `F.linear` BF16 at rows 1024…4480 step 64 for each projection shape and read tok/s per row count. If cliffs exist,
  pick the chunk (a multiple of 1088) on a plateau, and keep mixed-step row counts (1088 + decode rows) off a cliff.
- **Side benefit of a larger chunk [I].** The dequant-once path re-widens the whole context once per layer per chunk;
  at 150k context that is ~0.9 GB of traffic per layer, maybe 2–4 % of an A100 chunk step. A 4352 chunk halves it.
  Binding constraint: T_c doubles, so only with the TPOT slack of 1.1.
- **Exactness.** Mathematically exact. Row grouping changes kernel choice and therefore BF16 rounding.

### 1.3 Sub-block GDN checkpoint at the sibling divergence point

- **Sources.** FrontierReplay (arXiv 2611.26020): https://arxiv.org/html/2611.26020v1 **[R]**. vLLM PR #46384
  "support partial prefix cache hit for hybrid model": https://github.com/vllm-project/vllm/pull/46384 **[R]**.
  vLLM issue #40696 **[S]**: https://github.com/vllm-project/vllm/issues/40696. RFC "Application-Directed Prefix
  Checkpoints" (#55697, PRs #55873/#55875/#55876, all open):
  https://discuss.vllm.ai/t/rfc-pr-stack-application-directed-prefix-checkpoints-for-hybrid-gdn-mamba-up-to-7-6x-speedup-on-l40s/2949
  **[R]**. TokenSpeed design (checkpoint slot on the radix node, copy-on-write):
  https://pytorch.org/blog/up-to-580tps-new-speed-record-of-qwen3-5-397b-a17b-on-gpu-for-agentic-workloads-with-tokenspeed/
  **[R]**.
- **What it is.** Keep one exact recurrent-state checkpoint at the end of the shared book text, so a sibling prefills
  only its own ~220–320 tokens instead of resuming from the last 1088-token grid point.
- **Evidence.**
  - FrontierReplay [R], on vLLM 0.30 with **Qwen3.5-9B** and an A800: the block grid leaves 2–8 % of reusable prefix
    tokens unserved on Qwen. Cutting the forward pass at reuse boundaries costs 1.05–1.09× more prefill steps on
    LongBench. Their fix runs the prefill uncut, logs ≤ 1024 tokens of recurrent-layer inputs, and replays only the
    state transitions (5.8–36.9× cheaper per token than prefill; states "identical bit for bit"). LongBench, Qwen3.5-9B:
    goodput 1.23×, median TTFT 114 → 62 ms. No code released.
  - PR #46384 [R]: `--prefix-match-unit 16` (later renamed `hash_block_size` per a downstream commit) separates match
    granularity from the physical block; the Mamba manager stores a state "only when a step lands on the boundary".
    Benchmark: second request of 10k + 200 tokens 0.134 → 0.096 s. A user comment says hit rates stay low on
    shared-prefix workloads "because only the final aligned boundary is retained" — that is our case: the summary's
    final boundary lies inside its own unique suffix.
  - RFC #55697 [R]: kernel microbenchmark only (1 producer + 16 consumers, 12.70 → 1.67 ms on an L40S); no maintainer
    reply, nothing merged.
- **Why it could matter here [I].** Each of the 5 siblings recomputes on average ~544 shared tokens at the deepest
  context, where a token costs ~1.2× the book average. 5 × 544 × 1.2 ≈ 3.3k average-token equivalents ≈ **2.5 % of a
  130k book** (4.4 % at 74k, 1.3 % at 250k). Sibling TTFT 0.73 s → ≈ 0.3 s [L for the 0.73]. Shorter suffixes also
  trim the cold chunk in mixed steps less often.
- **Effort.** Medium–high. DESIGN.md records `--enable-mamba-shared-prefix-checkpoint` as not applicable because it
  needs a sub-block match unit. **Re-check that against #46384**: the match unit only has to divide every group's block
  size (1088 = 17 × 64). If v0.34 exposes it, the remaining work is making the checkpoint land on the divergence point
  (known when sibling 1 arrives — tokenization reuse already computes it). Our v2 experiment showed sub-block chunks
  take a slow path (160 tok/s) [L]; that path must not be hit per chunk.
- **Exactness.** Exact.

### 1.4 Sliding-window KV for the MTP layer

- **Source.** Ours [L]: the MTP layer adds a 9th attention layer's KV (+12.5 %); zeroing its attention everywhere
  drops acceptance 0.73 → 0.38; layer-31 attention is already skipped for chunks > 4096 tokens before the prompt end.
  vLLM has sliding-window KV groups whose out-of-window blocks are freed **[M]**; PR #45845 extends their retention
  interval to Mamba groups **[R]**: https://github.com/vllm-project/vllm/pull/45845
- **What it is.** Declare the MTP layer's attention as a window of the last W tokens. Far book tokens then need no MTP
  K/V, no layer-31 MLP and no final norm.
- **Gain [I].** KV pool 280k → ≈ 315k tokens at the same 5.0 GiB (fewer memory head-of-line waits; the S2 table shows
  several misses by < 30k tokens). Prefill −2–3 % (1/32 of the MLP GEMMs plus the MTP projections). EXPERIMENTS.md
  already lists the compute part as "≈ 3 %, not queued"; the KV-capacity side is the new argument.
- **Risk.** Draft acceptance. The all-zero result does not tell us what a window does. Offline test first: acceptance
  vs W ∈ {1k, 4k, 16k} on two books. Output stays exact either way.
- **Effort.** Medium (KV group spec for one layer + offload connector interaction).

### 1.5 In-process co-execution of decode beside prefill

- **Sources.** Nexus (arXiv 2507.06608 v5): https://arxiv.org/html/2507.06608v5 **[R]**. Drift / PD-multiplexing
  (arXiv 2504.14489): https://arxiv.org/html/2504.14489v1 **[R]**. RAPID-Serve (arXiv 2601.11822):
  https://arxiv.org/html/2601.11822v1 **[R]**. Bullet (arXiv 2504.19516) **[S]**.
- **What they do.**
  - Nexus: one vLLM-based engine, prefill and decode as coroutines on separate streams, SMs split with **CUDA Green
    Contexts** (~150 lines of extension), layouts pre-created. Decode gains < 3 % per extra 10 % of SMs beyond 50 %;
    prefill FFN keeps scaling. A 10k-token prefill KV raised a co-running decode batch's latency by 36 %.
  - Drift: Green Contexts in one process on A100 (splits 108/0, 84/24, 72/36, 0/108); contention slowdown < 7 % at
    p90, 17 % max over 8,600 cases; ~10k lines on SGLang; CUDA 12.8.
  - RAPID-Serve: two processes sharing weights and KV by IPC, AMD-only CU masking; interference on attention kernels
    ≤ 2 % for prefill and 2–5 % for decode.
- **Why the gain is small here [I].** Their baselines lose because decode waits behind whole prefill batches. We
  already let decode rows ride in chunk steps for free; the only waste is decode-only steps. That is ~5 % of wall time
  at PSI 2 on the 3090 and perhaps ~10 % on the A100 (T_c shrinks ~4×, T_d ~1.7×). Co-execution could recover most
  of it minus ≤ 7 % interference. A slack ledger (survey2-slo, proposal 3) or the larger m of 1.1 gets much of the
  same with far less code.
- **Effort / risk.** High: a second forward on another stream inside vLLM's single-step loop, shared KV writes, GIL.
  **Rule risk:** the rules forbid hiding memory in separate processes, so MPS-style two-process designs (RAPID,
  Semi-PD) are out; only in-process streams / green contexts qualify.

### 1.6 sm80 GDN kernels

- **Sources.** FlashQLA README: https://raw.githubusercontent.com/QwenLM/FlashQLA/main/README.md **[R]**; paper
  (arXiv 2611.32039): https://arxiv.org/html/2611.32039v1 **[R]**; blog:
  https://alibabacloud.com/blog/flashqla-cp-bwd-friendly-fused-linear-attention-kernels-for-gdn_603084 **[R]**.
  FlashInfer GDN prefill kernel: https://github.com/flashinfer-ai/flashinfer/pull/3001 **[R]**; vLLM enablement:
  https://github.com/vllm-project/vllm/pull/40717 **[R]**; vLLM post:
  https://vllm.ai/blog/2026-08-06-qwen35-25k-tps **[R]**. Google TPU playbook:
  https://developers.googleblog.com/systems-engineering-playbook-optimizing-qwen-35-397b-moe-on-ironwood-tpu7x/ **[R]**.
- **Availability on an A100: none.**
  - FlashQLA (MIT, TileLang): SM90 / SM100 / SM103 / SM120 / SM121 only, CUDA ≥ 12.8.
  - FlashInfer `gdn_prefill`: a Hopper path and a Blackwell CuTe-DSL path (head size 128, CUDA 13). vLLM's
    `--gdn-prefill-backend` falls back to Triton/FLA elsewhere.
- **Numbers.** FlashQLA: 1.7–3.1× forward over the FLA Triton kernel on one H200/GB200; full-model TTFT only ≈ 5 %
  better at 32K under TP8 "because GDN was only part of TTFT". FlashInfer Blackwell: 1.02–5.78× on the kernel,
  1.13× end-to-end prefill at ISL 8192 on 8×B200.
- **What is portable to Triton on sm80.**
  - Why FLA is slow (blog [R]): intermediates (W, U, S) are written to HBM and re-read by the next kernel, and the
    recurrent kernel launches only `batch × heads` thread blocks.
  - Gate factoring (paper [R]): A = Γ A′ Γ⁻¹ with A′ = (I + StrictLower(B K Kᵀ))⁻¹ gate-independent; chunk transition
    M = γ_C (I − Kᵀ A′ B K). Exact.
  - Partitioned context parallelism (paper [R]): the chunk recurrence is affine in the state, so partitions can run
    in parallel after a zero-state rollout plus a sequential correction. **Exact.** Their extra "decay-aware
    preparation" (truncated rollout, TOL = e⁻¹⁰, 6–8 warm-up chunks) is **approximate** — do not port it.
  - Google [R]: causal conv1d fused into the recurrence; an algebraic rearrangement that skips the post-rank-1 matmul.
- **Gain [I].** See 2.1: if the recurrence kernels are 1–2 % of prefill on the 3090, they are perhaps ~5 % on an A100
  (GEMMs speed up ~4×, ALU/memory-bound Triton kernels much less). A 2× kernel then buys ~2–3 %. High effort.

---

## 2. Things to verify before spending effort

### 2.1 What the "≈ 20 % linear-attention core" consists of [I]

The brief says prefill ≈ 59 % MLP GEMMs + ≈ 20 % linear-attention core. The 12-06 profile [L] says GDN + conv1d
kernels are 0.9–1.7 % of prefill. Both fit if "core" means the GDN mixer module including its projection GEMMs:
(in_proj 3 units + out_proj 1 unit) / (MLP 9 units) × 24/32 × 59 % ≈ 19.7 %. If that reading is right, 80 % of prefill
is dense BF16 GEMM that cuBLAS already runs near peak, FlashQLA-class work is worth ≤ 3 %, and item 1.2 is the only
GEMM-side lever. If instead the Triton recurrence kernels really are ~20 % on the A100, item 1.6 moves to the top
(a 2× kernel would be ~10 %).

### 2.2 Everything kernel-level was tuned on a throttled 82-SM 3090 [I]

One or two hours on a rented A100 would settle, in order: the GEMM row sweep of 1.2; the share of the Triton GDN
kernels; FlashInfer BF16 vs FP8 vs FA2 at head_dim 256; the dequant pass cost per chunk; decode step time (which sets
T_d and therefore f*).

### 2.3 A data point on hybrid vs dense prefill [S]

A 2026 book-length preprint (arXiv 2611.10845) reportedly measured Qwen3-8B at ~93k tok/s (8k context) and ~180k
(28k) against ~35k tok/s for Qwen3.5-9B, batch 8, vLLM 0.23, i.e. the hybrid 2.6–5.2× slower. Snippet only; the
abstract page does not contain it and the hardware is unknown. It predates the fused gather/scatter and the
FlashInfer GDN kernels. Treat as a hint that the GDN path can dominate on fast GPUs, nothing more.

---

## 3. HTTP robustness (aiohttp client → uvicorn)

Read from the official `bench.py` [L]: one `ClientSession(timeout=ClientTimeout(total=3600),
TCPConnector(limit=0))`; `async for line in resp.content`; lines starting with `:` are skipped; every other non-empty
line must parse as JSON; non-200 status or any exception = failed request; TTFT = first non-empty `text`.

**No second failure mode with the frequency of the 5-second race was found.** Residual items, most relevant first:

1. **3600 s total timeout [L].** Any request whose queueing + service exceeds 3600 s fails. The S4 backlog already
   reaches 1053 s. An age guard (absolute priority once a request is older than ~2500–3000 s) costs nothing.
2. **Second uvicorn keep-alive race** (issues #1637 / PR #2243, merged 2024-02-10, apparently released in 0.27.1)
   **[R]**: https://github.com/encode/uvicorn/pull/2243. The keep-alive timer was armed after the next request had
   already arrived, then fired `timeout_keep_alive` seconds into that request. With a 5 s timeout and prefills of tens
   of seconds this kills the in-flight request. Fixed upstream, and moot at 3600 s. Action: confirm uvicorn ≥ 0.27.1 in
   the image. Any server value above the client's 15 s keep-alive closes the idle race [L]; staying above the longest
   request (3600 s) also covers this late-arming bug on an old uvicorn.
3. **Independent confirmation of the 5 s race** **[S]**: vllm-omni PR #1841 fixed benchmark `ServerDisconnectedError`
   by raising `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` (60 in CI, 120 in its test plan).
4. **Mid-stream errors are not counted as failures [L + I].** A `data: {"error": …}` frame has no `choices`, so the
   client records a success with truncated text. The cost is ROUGE (60 % floor), not the failure count. A server
   crash mid-stream raises `ClientPayloadError` and does count.
5. **Idle streams.** A queued request sends zero bytes for up to hundreds of seconds. On a local docker bridge that is
   safe (conntrack keeps established TCP flows for days) [M]. If any proxy sat in between, an SSE comment line
   (`: ping`) would keep the flow alive, and the client explicitly ignores `:` lines [L]. Do not ship this unasked:
   it is adjacent to the "falsifying streaming timing" rule even though TTFT is unaffected.
6. **`readline` limit [M].** aiohttp raises `ValueError("Chunk too big")` when one line exceeds 2 × 64 KiB. Normal
   SSE frames are far smaller; just never combine a large `--stream-interval` with echo.
7. **Strict UTF-8 [L].** `line.decode()` fails on an invalid byte sequence. vLLM serialises valid UTF-8 (U+FFFD for
   cut sequences) [M]. Cheap check: scan the outputs of the 86-book run for U+FFFD and for empty outputs.
8. **Event-loop stalls, not failures.** Tokenizing a 500k-character prompt (254 ms) and parsing ~1 MB JSON bodies
   stall every stream's writes; vLLM moved tokenization to a thread pool (PR #10635) and issue #25301 describes
   tokenization queueing under long contexts **[S]**. Tokenization reuse already removes it for siblings.
9. **Nagle [M].** asyncio and uvloop set `TCP_NODELAY` on TCP transports by default; no 40 ms delayed-ACK stalls
   expected. One `ss -ti` look would confirm.
10. **Context limit edge [M].** A prompt close to 262,144 tokens with `max_tokens` 1200: confirm vLLM clamps instead of
    answering 400. A synthetic 262,000-token prompt tests it.
11. Not an issue [M]: `--limit-concurrency` and `limit_max_requests` unset, backlog 2048, h11 size limits apply to
    headers only, no known false-positive `http.disconnect` aborts found **[S]**.

`--stream-interval` does not improve measured TPOT [I]: the client derives it from the first and last timestamps.

---

## 4. Checked, already in the image or not applicable

- **vLLM v0.34 Qwen3.5 items [R]** (https://newreleases.io/project/github/vllm-project/vllm/release/v0.34.0): fused
  norm/gate + quant (#64509), GDN `in_proj` overlap (#64425, #64999; active only under CUDA graph capture per the
  TokenSpeed description), fused GDN prefill state gather/scatter 1.16–1.50× (#66064), breakable CUDA graphs (#51012),
  completion stream frames ~9× faster (#52875), cache-aware admission (#54625), int32 prompt ids (#62702), 45–50 %
  less KV block allocation CPU (#65831). All already in the base we run.
- **vLLM "25K TPS/GPU on Qwen3.5" post [R]**: disaggregated 8×B200/GB200, prefix caching off, `--stream-interval 100`,
  16,384-token prefill batches of 8k prompts. Nothing for one GPU at 100k+ context.
- **Kimi K3 post [R]** (https://vllm.ai/blog/2026-09-13-kimi-k3-performance-optimization): checkpoint export inside
  one prefill pass (#52789), zero-copy mixed spec batches (#56159), ReplaySSM (#51855), adaptive token budget
  (#51725). Decode / KDA / multi-GPU; Qwen align mode already checkpoints at chunk ends.
- **TokenSpeed [R]**: index indirection for speculative state, fused QK-norm + RoPE + gate, dual-stream `in_proj`,
  no D2H syncs between graphs. Decode-side and launch-bound; our decode is bandwidth-bound and prefill GPU-bound.
- **Google TPU playbook [R]**: BF16 recurrent state "doubled vector throughput" — a numerics change, and vLLM's
  Qwen state is FP32; not proposed.
- **Sparse long-context decode for hybrids (arXiv 2611.06133) [R]**: approximate (window + pinned prefix + top
  budget); 2.2× decode at 256k. Rejected for exactness. UniPrefill, RBS-Attention, ATFlash: titles only, sparse
  prefill, same class as survey2's rejections.
- **Other hybrid-cache papers [S]** (SuffixReplay 2609.33477, LinearKV 2608.11231, DASC 2608.30386, HiState
  2610.41508, HybridCache NeurIPS 2026): approximate replay or multi-turn retention policies; FrontierReplay reports
  up to 17 % accuracy loss for the approximate replays. Only 1.3 is relevant.
- **SGLang hybrid post [R]**: MambaRadixCache with two LRU lists, per-draft-token state slots. Same design space as
  vLLM align mode; no prefill kernel work.
- **CUDA graphs / torch.compile for prefill [I]**: a chunk step is a few hundred kernels over 0.3–1.5 s; launch
  overhead is noise.
- **Strassen-type exact GEMM [I]**: needs sums of BF16 operands, which round; error grows and tensor cores gain
  nothing. Rejected.
- **GEMM-form attention via cuBLAS [I]**: the softmax passes over a materialised score matrix are memory-bound and
  cost about as much as the GEMM itself. No win over a fused kernel.
- **Scheduling beyond EDF / SJF-with-aging**: nothing new since survey2-slo. Nexus uses shortest-prompt-first with an
  age term; Drift preempts with stack depth 1.
- **LMCache / Dynamo [S]**: LMCache's Qwen3.5 recipe only notes that align mode is experimental and required. Dynamo
  material is about multi-node disaggregation.

## 5. Not found

- A100 or sm80 numbers for any GDN kernel, for FlashInfer at head_dim 256, or for Qwen3.5-9B long-context prefill.
- A vLLM v0.35 release-notes page.
- Whether `--prefix-match-unit` / `hash_block_size` exists in the v0.34 we ship (source not available on this host).

## 6. Competitions and leaderboards

- **No public write-up of a single-GPU LLM-serving contest with an SLO + accuracy gate was found** in English,
  Korean or Chinese searches. Stated plainly: this section has no technique to offer.
- NeurIPS 2023 LLM Efficiency Challenge: a fine-tuning contest, not serving **[S]**.
- "Efficient Qwen Challenge" (AdaptFM workshop, Seoul, July 2026) **[S, LinkedIn only]**: the 2nd-place entry used
  lossless suffix speculative decoding. Our simulation already says prompt lookup gives 6.1 tokens/step on the "next"
  answers and 1.08 on summaries [L].
- MLPerf Inference v6.0 / v6.1 vendor posts **[S]**: llm-d routing by KV utilisation and queue depth (Red Hat),
  prefill/decode disaggregation across H200 + MI350X (Cisco), Dynamo disaggregation (NVIDIA), request reordering for
  contiguous memory access (AMD). All multi-GPU. Red Hat v5.1: automated parameter search beat hand tuning by 5–6 % on
  the H100 server scenario — our knob count is small, but a scripted sweep of chunk size × PSI × draft depth on the
  target card is the same idea.
- vLLM topping the Artificial Analysis leaderboard **[S]**: attributed partly to draft-model metadata fixes that
  raised acceptance at later draft positions — consistent with 1.1.
