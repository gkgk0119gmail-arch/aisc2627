# System design — AISC 26/27 Qwen3.5-9B serving

Status: draft, being filled from `papers/*.md` and `EXPERIMENTS.md`. Sections marked TODO are pending the paper notes.

## 1. Problem statement (what we are optimizing)

- Rank = QPS = ok_requests / (last_done − start), **only among teams with 0 errors, accuracy ≥95 % mean / ≥60 % per request vs the A100 BF16 baseline, and TTFT, TPOT ≤10× the single-run values.** **Confirmed by the organizers (RULES_qna.md, Q&A #20071707/#20127248)**: SLO is judged **per request**, thresholds from the *baseline system's cold single run* → TTFT threshold loose (10× a cold 20–60 s prefill), TPOT threshold tight (10× ~15–25 ms A100 decode ≈ 150–250 ms **per request mean interval**, short outputs most at risk).
- So the objective is *goodput*: throughput subject to hard SLO and accuracy constraints (DistServe's framing). Any change that raises throughput but breaks one request's SLO or accuracy is worthless.
- The hidden workload is unknown. Design for a **family of scenarios** (`scripts/scenarios.md` S1–S7), not for the sample.

## 2. Fixed facts (measured)

| item | value | source |
|---|---|---|
| model | Qwen3.5-9B, 32 layers = 24 Gated DeltaNet + 8 full attention (GQA 4 KV heads × 256) | EXPERIMENTS.md |
| weights on GPU | 16.71 GiB lm-only; **14.81 GiB with the embedding table in host memory** | start_embuva |
| KV per token | 32 KiB BF16 / 16 KiB FP8 (only the 8 attention layers hold KV) | EXPERIMENTS.md |
| SSM state per sequence | ≈48 MiB (24 layers) per checkpoint | EXPERIMENTS.md |
| KV pool (cand1) | 5.5 GiB FP8 = 349k tokens ≈ 2 books of 170k | start_embuva |
| dataset | 103 books, 31 ≤100k, 26 ≤150k, 14 ≤200k, 4 ≤212k, **11 in 212–262k**, 17 >262k | results/book_lengths.txt |
| sample workload | 10 books × (1 summary 1200 tok + 3 next + 2 blank 128 tok), 6 siblings share 99.8 % prefix, Poisson 0.1/s, last arrival 554 s | workload_stats |
| accuracy FP8 KV vs BF16 | ratio 1.003–1.008, 0 requests <60 % | ref_bf16kv_uva |
| local 3090 | thermally throttled (~700 MHz); prefill ~1.5–4k tok/s; A100 assumed ~3× faster | EXPERIMENTS.md |

Time budget per book on the A100 (estimate, see papers/flashattention2.md): a 150k-token book ≈ 2.0e15 GEMM + 1.5e15 attention FLOP → ~20–25 s; a 200k book ~30–35 s; the 1200-token summary decode ≈ 1200 × ~15–20 ms ≈ 20 s. Books arrive every ~55 s → the sample leaves ~50 % headroom; at 2× load there is none unless prefill and decode overlap perfectly.

## 3. Architecture (submitted v0.10.0 = cand11 = cand9 + short detokenizer prefill + cheaper tokenizer reuse + deadline cap 2700 s (cand10, never submitted on its own) + extra recurrent-state checkpoint for siblings; v0.9.0 = cand9 = cand8 + interior prefix-match boundaries (sibling resume at the shared-prefix junction) + deadline cap 3000 s; v0.8.0 = cand8 = cand7 + deadline-ordered admission + prefix match unit 64 + MTP tail skip; v0.7.0 = cand7 = cand6 + HTTP keep-alive 3600 s; v0.6.0 = cand6 = cand5 + exact BF16 attention + DCE + tokenization reuse; v0.5.0 = cand5 = cand4 + gated urgency admission; v0.4.0 = cand4 = cand3 + MTP; cand3 = fallback without MTP)

```
client ──SSE──> vLLM v0.34 OpenAI server
                  │ scheduler: FCFS + cache-aware admission (window 16), chunked prefill 2176 tok (= 2 Mamba blocks),
                  │            prefill only every 2nd step (AISC_FORCE_PSI keeps it on under backlog)
                  │ KV: FP8, fixed 5.0 GiB pool (~280k tok; 5.5 GiB / 349k without MTP) + 64 GiB host offload (native)
                  │ weights: BF16 on GPU, embed_tokens in pinned host RAM (UVA view, plugin aisc_patches)
                  │ decode: MTP speculative (checkpoint's own head, 1 draft token)
                  │ max-model-len 262144 (the 11 longest books need it)
                  └ attention: FlashInfer (FP8 KV), GDN: Triton chunkwise kernels
```

Levers, in the order we believe they matter for the hidden workload (to be confirmed by the paper notes and the scenario runs):

1. **Correctness envelope first**: max-model-len 262144; never a 400/OOM. Memory headroom on the A100 (24 GiB cap) vs local must be re-derived — the eval has ~1.4 GiB more than our 3090.
2. **KV capacity** (books resident at once): FP8 KV ✅, embedding offload ✅, host KV offload (`--kv-offloading-backend native --kv-offloading-size <GiB>`) for a 3rd+ book. Source check (v0.34 `offloading_connector.py` + `offloading/config.py`): the native connector offloads *every prefix-cacheable KV group*; in Mamba `align` mode the GDN state group is prefix-cacheable, so **SSM state blocks are offloaded too** (a host hit is a real hit). Loading a 200k book from host ≈ 3.2 GiB / ~25 GB/s ≈ 0.13 s vs ~20–45 s re-prefill → always load, never recompute (CacheGen's break-even analysis). Lossy KV compression (CacheGen, KIVI <8 bit) rejected: accuracy rule, no hybrid kernels. **Empirical result (S4): host hits work (10.7 % external hit rate) but the engine crashed after 27 min with an illegal memory access in FlashInfer prefill → with FP8 KV this is unsafe as shipped.** Isolating: BF16 KV + offload (block 576; also a better TPOT chunk) queued; **BF16 branch closed**: BF16 KV needs 8.12 GiB for one 262144-token request → does not fit under the cap. FP8 KV is mandatory; the offload stability therefore has to be established on FP8 (repeat runs queued; the caw16 run was clean).
3. **Scheduling under overload** (vLLM 0.34 has the knobs; Orca/Sarathi/DistServe notes):
   - `--cache-aware-admission-window N` (+`-threshold`, default 0.5 KV usage): admit waiting siblings of a resident book ahead of a cold book → avoids evicting a book whose siblings are still coming (SGLang/Preble idea, built in).
   - `--scheduler-reserve-full-isl` (default on) + `--max-num-active-seqs` + `--watermark`: admission instead of preemption; a preemption = recompute of a 100k+ prefill, never acceptable.
   - `--prefill-schedule-interval N`: decode-only steps between prefill steps = the single-GPU stand-in for DistServe's decode instance. **As shipped it is disabled under backlog** (`prefill_capacity_bound`), measured: no TPOT change (c2_b2048_psi2_s3). Plugin `AISC_FORCE_PSI=1` clears the flag each step so the interval holds under load — **measured: worst TPOT 10.7× → 6.5×, TTFT 4.5× → 4.0×, req/s unchanged (d2_fpsi2_s3). Adopted.**
   - `--long-prefill-token-threshold` (Sarathi's stall-free cap) — must be a multiple of 1088.
   - Constraint learned (v2): every token cap/chunk must be a multiple of the Mamba block (1088 FP8).
   - Waiting-queue order we want (SGLang/Preble/FastServe, sizes are known): cached & short (≤128 tok) → cached summaries → cold books by arrival. The built-in window gives (−cached, arrival); the max_tokens tie-break needs a `--scheduler-cls` subclass overriding `_reorder_waiting_by_cached_prefix`. Stay on **fcfs**: `priority` changes the preemption victim to the lowest-priority *running* request (would recompute a 200k summary).
   - Host KV offload is **explicitly allowed** (rules.md: "KV cache 관리 기법 일체: paging, prefix caching, CPU offloading, KV 양자화, eviction, chunked prefill, admission control"); container host memory limit 512 GiB (Q&A).
   - Marconi robustness item: sibling 1's Mamba checkpoint = floor((len−1)/1088)·1088; if the first-arriving sibling has a long suffix (next/blank, 220–320 tok) the checkpoint can lie past the divergence point (~25 % chance) → sibling 2 misses the SSM state = full re-prefill. Sample: 0/10 books affected (summary arrives first). Fix if S4/shuffle shows it: pin `shared_prefix_boundary` for 0-cached requests at floor((len−512)/1088)·1088 (~50 MB/book).
4. **Prefill speed**: **bug-class finding**: `_mamba_block_aligned_split` trims a chunk to the last block boundary, so `--max-num-batched-tokens 2048` gives an effective 1088-token chunk per step (960 tokens of budget wasted, ~2× more steps than needed). Sweep 2176 / 3264 / 4352 (multiples of 1088); pick the largest whose max TPOT stays < 10× solo (Sarathi recipe). Memory: activation peak grows with the budget (0.35 GiB at 2048); check headroom. Kernel side (flashinfer/flashattention2/gated-deltanet/hydragen notes): FlashInfer FP8 + split-KV + JIT on sm80 are already active via vLLM; GDN layers are <1 % of prefill FLOPs and decode ~0.1 ms/token (nothing to optimize); vLLM 0.34 **removed cascade attention**, so Hydragen-style shared-prefix decode would be a custom attention-backend plugin on FlashInfer's `MultiLevelCascadeAttentionWrapper` — 2–4 days, gains only the TPOT tail (6-sibling decode step ~22 → ~12 ms), req/s ≈ 0 → **deferred**; measure sibling co-decode frequency first. A100 cost model: dense ≈13.6 GFLOP/token, attention FLOPs = GEMM FLOPs at ≈170k context; 200k book ≈ 30–35 s, 120k book ≈ 15 s; later chunks up to 3.5× slower than the first (140 → 500 ms at 2048 tokens).
5. **Decode speed / TPOT ratio**: the SLO threshold is fixed by the organizers' baseline (BF16, no spec-decode) single run, so anything that speeds up *our* decode widens the TPOT margin directly. **MTP speculative decoding** with the checkpoint's own MTP head (**allowed**, Q&A #20071707: "지정 모델의 체크포인트에 포함된 MTP를 활용한 Speculative Decoding은 허용됩니다") — `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`, vLLM 0.34 resolves `Qwen3_5MTP` from `mtp_num_hidden_layers=1`. ~2 tokens/step at the same step time → TPOT roughly halves. Cost: MTP layer weights + its KV (~1 GiB) → locally test with KV 4.5 GiB; also unlocks `--enable-mamba-shared-prefix-checkpoint`. Rule check: not a draft *model* (weights are part of the specified checkpoint); outputs are identical to greedy decoding (verification step).

## 4. Risk register

| risk | impact | mitigation |
|---|---|---|
| hidden book 212–262k tokens | HTTP 400 → disqualified | max-model-len 262144 (cand2) |
| UVA embedding offload judged as "UVM cap bypass" | disqualified | **Largely resolved**: organizers allowed "BF16 embedding table on CPU with per-token transfer to GPU" (Q&A) and rules list CPU offloading of weights/KV as allowed; UVA = pinned memory + cudaHostGetDevicePointer, not cudaMallocManaged. Optional belt-and-braces: explicit per-step gather-copy instead of a zero-copy view |
| per-request TPOT ≤10× cold baseline for *short outputs* (4–6 tokens) | one request over → disqualified | organizers declined to add a floor/exclusion (Q&A #20072948). Must keep every decode interval small: MTP, prefill interleave, block-aligned chunks; measure worst TPOT/solo per run |
| A100 FP8 KV path differs from 3090 (sm80 vs sm86) | startup failure / accuracy | cannot test locally; keep BF16-KV fallback config documented |
| per-request 60 % rule on low-scoring summaries | one request fails → disqualified | keep FP8 only (verified), never go below 8-bit KV |
| hidden load ≫ sample | SLO (TTFT) breaks | scenario S2/S3 testing; admission + decode protection |
| local measurements (throttled 3090) mislead | wrong decisions | A/B back-to-back only; TIME_SCALE normalisation |

## 5. Scenario matrix — results

See `scripts/scenarios.md` for definitions. Fill one row per candidate × scenario (normalized req/s, errors, SLO margin, accuracy ratio).

| candidate | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---|---|---|---|---|---|
| cand1 | 0.1082 ✅ (TPOT 10.5×) | 0.0963 (TTFT 8×, TPOT 10.8×) | S3=3×: not run; 2× (k=1.5): 0.0724, TTFT 11× ✗ | | | | |
| cand2 chunk 2176 | 0.1082 (TTFT 4.5×, TPOT 10.7×, peak +0.3 GiB) | | | | | | |
| cand2 chunk 3264 | 0.1082 but TTFT 5.5×, **TPOT 18.9× ✗** → rejected | | | | | | |
| cand2 psi2 (shipped) | 0.1082, TPOT unchanged 10.7×, TTFT 5.4× → no effect under backlog | | | | | | |
| cand2 default | | | | | **0 errors (max 227k) ✓**, 0.0829, TTFT max 780 s (1 long book fits at a time) | | |
| cand2 MTP / MTP+psi2 | running | | | | | | |
| cand2 S4 interleave base | | | | 4 timeouts ✗, 0.032, hit 0 % | | | |
| cand2 + offload64 (FP8) | | | | **server crash** (illegal memory access, FlashInfer) ✗ | | | |
| cand2 + offload64 + caw16 (FP8) | 0 err, 0.1082, TTFT 38/164 (4.1×) ✓ | 0 err, 0.0723, TTFT 11× (compute-bound, = cand1) | | **0 err, 0.1082, hit 30 %+75 % host** ✓ ×2 runs (TTFT max 911–935 s) | | | |
| dev2 FORCE_PSI 2 | **0.1082, TTFT 4.0×, TPOT 6.5×** ✓ | | | | | | |
| dev2 MTP (KV 5.0) | **0.1082, TPOT mean 73 ms (−46 %), worst 7.5×**, acc 1.005 ✓ | | | | | | |
| dev2 MTP + FORCE_PSI 2 | **0.1082, TPOT mean 56 ms, worst 5.5×, TTFT 4.8×** ✓ | | | | | | |
| **cand4** = cand3 + MTP (KV 5.0) | **0.1082, TTFT 4.8×, TPOT 5.3×**, peak 23.35 GiB ✓ | **0.0750, TTFT 10.9× (!), TPOT 5.5×** | | **0.1082, TPOT 2.5×** ✓ (TTFT max 972 s, acc 0.989) | **0 err (max 227k), 0.0867, TPOT 6.3×** ✓ (no-args image) | | |
| cand4 image, no args (= eval path) | **0.1082, TTFT 4.6×, TPOT 5.4×, acc 1.007** ✓ → **submitted v0.4.0 (2026-12-05)**; within-book shuffle ✓ (hit 80 %, blank TPOT 948 ms = 5.6×) | **1.5×: 0 err, 0.0967, TTFT 8.4×, TPOT 5.7×** ✓ | | rep2 ✓ identical (14 clean offload runs); random order ✓ (TTFT tail 869 s, host hit 46 %) | ✓ | **0 err, 0.1082, TTFT 8.0×, TPOT 5.8×** ✓ | **0 err, 0.2156 (ceiling), TTFT 2.6×, TPOT 4.0×** ✓ |
| **cand6** = cand5 + ATTN_BF16 + DCE(L31 4096) + TOK_REUSE | **0.1083** (cand5 0.1082), TTFT 5.1×, TPOT 5.9×, acc 0.854 ✓ | **k=1.5: 0.0717** (cand5 0.0706 b2b), TTFT mean 292 s (−10 %), size-aware 8.3×, TPOT 6.0× ✓ | | 0.1082 (= cand5), TTFT max 1053 s ✓ | **0 err (227k), 0.0863**, TPOT 6.3× ✓ | 0.1082, TTFT 8.2× ✓ | **0.2165**, TTFT 2.2×, TPOT 3.7× ✓ |
| **cand7** = cand6 + keep-alive 3600 s -> **submitted v0.7.0 (2026-12-08)** | **0.1083**, TTFT 4.5x, TPOT 5.7x, acc 0.853 ✓; keep-alive race 0 / 640 (cand6 default 44 / 640); all 86 books (516 req): 0 err, 9 req > 10x size-aware TTFT | k=1.5: 0.0768, TTFT 10.0x (size-aware 8.9x), TPOT 5.4x ✓ |  |  |  |  |  |
| **cand8** = cand7 + deadline-ordered admission (`AISC_EDF`) + prefix match unit 64 (`AISC_PMU`) + MTP tail skip -> **submitted v0.8.0 (2026-12-09)** | **0.1083**, TTFT 4.1x, TPOT 2.3x, acc 0.854 ✓; keep-alive race 0 / 640; all 86 books (516 req): 0 err, **0 req > 10x** size-aware TTFT (max 6.5x), worst TPOT 3.5x | k=1.5: **0.0835**, TTFT 9.5x (size-aware 6.2x), TPOT 2.6x ✓ |  |  |  |  |  |
| **cand9** = cand8 + interior prefix-match boundaries (`AISC_FINE_HITS`: siblings resume at the shared-prefix junction) + deadline cap 3000 s (`AISC_EDF_CAP`) -> **submitted v0.9.0 (2026-12-10)** | **0.1083**, TTFT 4.3x, TPOT 2.2x; **last request 0.28 s** (cand8 0.84 s); keep-alive race 0 / 640; all 86 books: 0 err, 0 req > 10x (max 7.3x), TPOT 3.3x | k=1.5: 0.0824, size-aware TTFT 6.5x, TPOT 3.1x ✓ |  | 0.1083, TTFT 5.6x, TPOT 3.0x, last request 0.38 s ✓ | 0 err, 0.0991 (cand8 0.0941), TTFT 4.4x ✓ | 0.1083, TTFT 4.1x ✓ | 0.2196, TTFT 2.0x, TPOT 2.5x ✓ |
| **cand10** = cand9 + short detokenizer prefill (`AISC_DETOK_SUFFIX`: the incremental detokenizer is primed with a 16-64 token suffix of the prompt instead of the whole prompt, about 55 ms less per 110k-token request) + cheaper tokenizer reuse (chunked prefix compare, 64k tail limit) + deadline cap 2700 s (image `aisc2627:cand10`, sha256:30119df9...) | **0.1083**, TTFT 3.7x, TPOT 1.9x; **last request 0.26 s**; keep-alive race 0 / 640; all 86 books: 0 err, 0 req > 10x (max 8.0x), TPOT 3.2x, longest request 1017 s; all 86 books at k=2.2 (overload): 0 err, longest request 2645 s (cand9 3450 s) | k=1.5: 0.0884, size-aware TTFT 6.2x, TPOT 3.5x ✓ |  | 0.1083, TTFT 5.1x, TPOT 2.6x, last request 0.35 s ✓ | 0 err, 0.1054, TTFT 3.1x ✓ | 0.1083, TTFT 3.2x ✓ | 0.2220, TTFT 2.0x, TPOT 2.3x ✓ |
| **cand11** = cand10 + extra recurrent-state checkpoint one cache block below the last block boundary of a cold prompt (`AISC_PRE_CKPT`: a sibling whose shared text ends before that boundary resumes there instead of recomputing the book from token 0) -> **submitted v0.10.0 (2026-12-11)** | **0.1083**, TTFT 3.8x, TPOT 2.4x; last request 0.26 s; keep-alive race 0 / 640; all 86 books: 0 err, 0 req > 10x (max 6.8x, cand10 8.0x), TTFT mean 75 s (cand10 122 s), longest request 726 s; all 86 books at k=2.2 (overload): 0 err, longest request 2219 s, 8 req > 10x (cand10 81) | k=1.5: 0.0903, size-aware TTFT 6.0x, TPOT 3.1x ✓ |  | 0.1083, TTFT 4.9x, TPOT 2.9x, last request 0.35 s ✓ | 0 err, 0.1053, TTFT 3.1x ✓ | 0.1083, TTFT 3.3x ✓ | 0.2205, TTFT 1.2x, TPOT 2.4x ✓ |
| **cand3** = FP8 + offload64 + caw16 + FORCE_PSI 2 | **0.1082, TTFT 4.3×, TPOT 6.8×** ✓ | **0.0766, TTFT 9.6×, TPOT 6.7×** ✓ | | **0.1082, TPOT 5.6×** ✓ (TTFT max 946 s) | | | |

## 6. Paper → design mapping (from `papers/*.md`)

| paper | adopt | reject / defer | why |
|---|---|---|---|
| vLLM PagedAttention | prefix residency as the dominant lever; admission instead of preemption (`--scheduler-reserve-full-isl`, `--watermark`); host swap tier = `--kv-offloading-*` | — | V1 preemption = recompute of a 100k+ prefill |
| Sarathi-Serve | SLO = k× solo exactly matches the rule; pick the largest block-aligned chunk (2176/3264/4352) keeping max TPOT <10× solo; `--long-prefill-token-threshold` ≥1088 | chunks <1088 | v2 showed sub-block chunks collapse throughput |
| Orca | iteration-level batching (already in vLLM); `--max-num-active-seqs` as explicit guard; `--cache-aware-admission-window` | — | FCFS is fine when relaxed cache-aware |
| DistServe | goodput framing; score configs by max(TPOT/solo), max(TTFT/solo) per request type; `--prefill-schedule-interval` as the single-GPU decode-instance stand-in | multi-GPU disaggregation | one GPU |
| Marconi | already in vLLM align mode (`--prefix-cache-retention-interval 0` = semantic checkpoints); never evict a book whose siblings are due; pin the shared-prefix checkpoint for robustness | FLOP-aware eviction | all cached objects are same-kind books |
| SGLang RadixAttention | longest-cached-prefix-first = `--cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0` | — | hit-rate optimal when cache ≥ longest request (349k > 262k ✓) |
| Preble | cached-first admission; prefill/decode interleaving; eviction protection for books with siblings pending | E2 multi-GPU cost model | single GPU |
| FastServe | skip-join ordering (sizes known: cached ~300 tok vs cold 100k+, 128 vs 1200 out); proactive host KV offload | time-sliced preemption | preemption = recompute |
| CachedAttention | book = session; GPU→host placement; always load (0.13 s) instead of recompute (20–45 s) | disk tier, layer-wise prefetch | 512 GiB RAM holds all books; PCIe ≫ break-even |
| CacheGen | loading-time model → never recompute a host-cached book | lossy KV compression | accuracy rule; FP8 already at 68–75 % on the weakest summary |
| InfiniGen | pinned host pool (not UVM: 30× slower page faults, and banned); book-level LRU | partial-KV attention; offline Q/K skewing | changes outputs; weight change |
| KIVI | — | 2–4 bit KV | ROUGE −3..−15 % on summarization at 7B; no hybrid kernel; capacity not the bottleneck |
| FlashInfer | already active (FP8, split-KV, JIT on sm80) | cascade attention backend | removed from vLLM 0.34; custom backend 2–4 days for TPOT tail only |
| FlashAttention-2 | cost model: attention = GEMM FLOPs at ~170k ctx; larger chunks +5–10 % prefill | — | A100 ceiling ~150–190 TFLOPS at d=256 |
| Gated DeltaNet | keep fp32 SSM cache; state only reusable from exact checkpoints (align mode does this) | SSM-side optimizations | <1 % of FLOPs, decode 0.1 ms/token |
| Hydragen | — | shared-prefix decode decomposition | needs batch ≥32 for big gains; b=6 here; same route as cascade |

## 7. Experiment queue (in order; each at TIME_SCALE=3 unless noted, A/B back to back)

Done (see EXPERIMENTS.md): 262144 ✓, chunk 2176 ✓ (3264 ✗), caw16 ✓, offload64 ✓ (FP8, stable with caw16), MTP ✓, FORCE_PSI 2 ✓, BF16 KV ✗ (does not fit).

1. **cand4 image final verification** (running): S4 interleave, then the *image with no arguments* (what the eval runs): S1, S5 long books, single cold run. Pass = 0 errors, no crash, acc ratio ≥ 0.95 and none < 60 %, TTFT/TPOT ≤ 10× solo on S1/S5. → **done, submitted `v0.4.0` on 2026-12-05.**
2. ~~Decide MTP vs KV at 2× load~~ **done**: `--max-num-seqs 12` (0.0734, TTFT 11.5×) and KV 5.25 GiB (0.0744, 11.0×) change nothing vs cand4 (0.0750, 10.9×) → 2× load is prefill-compute-bound, not KV/admission-bound.
2b. ~~Prefill chunk 3264 on cand4~~ **rejected**: S1 no TTFT gain, TPOT 5.3× → 6.6×; S2 TTFT −4 % only, TPOT 5.5× → 6.5×. 2176 stays. Larger chunks do not buy prefill throughput here (the Mamba chunk kernels + FP8 attention are already saturating the GPU at 2176).
3. **S6 burst** ✓ (12 at t=0: 0 err, 0.1082, TTFT worst 8.0×, TPOT 5.8×) and **S7 many short books** ✓ (90 req at 2× rate: 0 err, 0.2156 = ceiling, TTFT 2.6×, TPOT 4.0×) on the cand4 image.
3b. **Sibling order robustness**: `ORDER=shuffle` S1 (a next/blank request may arrive before the summary → Marconi checkpoint-miss risk; sample order is always summary-first) and a repeat S4 for offload crash counting. `--enable-mamba-shared-prefix-checkpoint` checked: needs a prefix match unit smaller than the Mamba block, which align mode does not give → not applicable.
4. Offload stability: keep counting clean runs (currently 6+/6 with caw16; 1 crash without). Add a watchdog note: if the eval log shows the FlashInfer crash → fall back to no-offload config (`v0.3.x`).
4b. **Urgency-ordered admission (`AISC_SJF=1`, dev3)**: the 2× wall is prefill-compute-bound, so the only TTFT lever left is *order*. Within the cache-aware window, cold requests are sorted by wait / cold-tokens (descending) instead of arrival: the TTFT SLO is a ratio to the solo TTFT ∝ cold tokens, so this serves the request nearest its limit first (SJF with built-in aging). Measured: 2× size-aware worst TTFT 10.0× → 9.0× but req/s −6 % (long books pushed to the tail); 1× is a loss (TTFT 4.7× → 5.4×, TPOT spike 957 ms). **Unconditional version not adopted** (eval load ≈ sample). S4: 22.8× → 13.6× size-aware, no starvation. → **Gated version (dev4, `AISC_SJF_GATE=4`)**: FCFS until a cold waiting request is already at wait ≥ 4× its estimated solo TTFT (cold tokens / online prefill-rate EMA measured in schedule()), then urgency order. Should equal FCFS on S1 and the urgency result on S2/S4. d4 (timing gate) turned out always-open (rate-estimate bug) → replaced by **gate v2: ≥ 3 different cold books waiting** (hardware independent, fail-safe fallback), image `aisc2627:cand5`. **Passed** (1×: 0 activations, = FCFS; 2×: 10.0× → 8.9×; S4: 22.8× → 13.6×; req/s −5.6 % at 2× from the longer tail). cand5 soak 6/6 clean → **submitted v0.5.0 (2026-12-06 03:01 KST)**. Loop stopped at the user's request. **User decisions (2026-12-05):** submit cand5 (= cand4 image + `AISC_SJF=1`, built as `aisc2627:cand5`) on 12-06 iff these pass with S1 ≈ FCFS; keep memory as is; keep MTP; overnight = soak 4 × (S1, S4) on cand5 with no args (`soak_c5_*`).
4d. **A100 memory headroom** (top risk: local peak 23.36 GiB vs 24 GiB cap): measure `--max-cudagraph-capture-size 16` on S1 (peak and TPOT) — queued; KV cannot go below 4.67 GiB with MTP.
4c. ~~Chunk 1088 as the short-output-TPOT fallback~~ **rejected**: TTFT +63 % at 1×, blank TPOT worse in the official order (174 → 432 ms), better only in shuffled order (948 → 437 ms).
5. Deferred: cascade attention backend, `--enable-mamba-shared-prefix-checkpoint` (needs a sub-block match unit → n/a in align mode).
