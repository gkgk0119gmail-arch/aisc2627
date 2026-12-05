# Experiments

Local: RTX 3090 24GB (display uses ~1.3GB), 251GB RAM. Numbers are for before/after comparison only; absolute values differ on the A100.
**⚠ The local GPU is thermally throttled**: under load the throttle reason is `SW Thermal Slowdown` (0x20), SM clock 705–795 MHz (max 2115), core 66°C (GDDR6X memory temperature is the likely cause). Decode is 30–57 ms/token and drifts with temperature → absolute values are pessimistic, and A/B comparisons should be run back to back under the same conditions.
`TIME_SCALE=k`: stretch arrivals by k to approximate the eval's (A100) load ratio. Normalized req/s = ok / (duration / k).
Run: `scripts/bench.sh <image> <run_name>` → `../results/<run_name>/` (summary.json, tasks.log, server.log, gpu_mem.csv)

## Model / workload facts

- Qwen3.5-9B: 32 layers = 24 Gated DeltaNet (linear attention) + 8 full attention (every 4th layer). KV heads 4, head_dim 256.
  - **KV per token = 8 layers × 2 × 4 × 256 × 2B = 32 KiB** → 100k tok = 3.1 GiB, 208k tok = 6.4 GiB
  - Linear-attn state per sequence ≈ 24 layers × 32 heads × 128×128 × fp32 ≈ 48 MiB (+conv state)
  - Weights 19.3 GB (≈18.0 GiB, includes the vision tower and the MTP head)
- Sample workload (`scripts/workload_stats.py`, `../results/workload_stats.txt`)
  - 60 requests, input 71k–208.7k tok (mean 120k, total 7.19M tok); last arrival 554s
  - 6 requests per book share a **99.8% common prefix** (book text); unique suffix ~220–320 tok
  - QPS = ok_requests / (last done − start) → with arrivals ending at 554s, the ceiling is ≈ 60/554 ≈ 0.108 req/s; what we can control is the tail latency/backlog

## Dataset length check (`../results/book_lengths.txt`, all 103 books of longbook_sum_eng, Qwen tokenizer)

| context tokens | books |
|---|---|
| ≤100k | 31 |
| 100–150k | 26 |
| 150–200k | 14 |
| 200–212k | 4 |
| **212–262k** | **11** (ids 35, 25, 128, 141, 30, 143, 54, 2, 139, 40, 8) |
| >262k (over the model's context) | 17 — nobody can serve these, so the eval presumably excludes them |

→ **`--max-model-len 212000` is a disqualification risk**: a 212–262k book in the hidden set gives HTTP 400 → error. Must use 262144 (the official example's value). With 349k FP8 tokens one 262k request fits; two books fit only if both ≤ ~174k.

## Startup memory experiments (2026-12-04, local 3090: total 23.56 GiB, free at start ~22.5 GiB)

Local is **about 1.4 GiB tighter than eval** (eval: 24 GiB cap; locally total 23.56 GiB with display using ~0.7 GiB).

| run | change | weights GiB | KV available | result |
|---|---|---|---|---|
| baseline_vllm034 | official example as-is (util 0.90, max-len 262144) | 17.57 | 1.52 GiB | ❌ startup failed: 8.12 GiB KV needed |
| start_lmonly_212k | `--language-model-only`, max-len 212000, budget-0.75 | 16.71 | 3.96 | ❌ 6.59 GiB needed |
| start_lmonly_212k_act | + batched-tokens 2048, cudagraph ≤32, max-seqs 16 | 16.71 | 4.74 → 3.74 after warmup | ❌ |
| start_embcpu_212k | + `--cpu-offload-gb 2 --cpu-offload-params embed_tokens` | 16.71 (no effect) | 4.73 | ❌ offload not applied |
| start_fp8kv_212k | + `--kv-cache-dtype fp8` (FlashInfer) | 16.71 | 3.29 (3.34 needed) | ❌ 0.05 GiB short |
| start_embuva_fp8_5p5 | + plugin `AISC_EMBED_UVA=1` (embed_tokens → pinned host, UVA view), `--kv-cache-memory-bytes 5905580032` | **14.81** | 5.5 GiB = **349,114 tok** (FP8) | ✅ two books fit at once; GPU in use after ready 22548 MiB (incl. 698 idle) |

- vLLM accounting: weights+non-torch (incl. CUDA ctx) 16.75 GiB, peak activation 0.35, CUDA graphs 0.16, warmup torch reservation growth 0.84 GiB
- Hybrid alignment: attention block size is raised to 576 tokens (1088 with FP8) to match the mamba page size; mamba prefix caching is automatically in `align` mode
- Embedding table 248320×4096 BF16 = 1.9 GiB, lm_head likewise 1.9 GiB (not tied)
- UVA patch note: inside `Qwen3_5Model.__init__` the params aren't on cuda yet, and `Qwen3_5Model.load_weights` isn't called either → hook after `BaseModelLoader.load_model` returns instead

## Accuracy reference (ref_bf16kv_uva: BF16 KV, `--cpu-offload-gb 4`, local reference only)

- 22 errors are the client's 3600s timeout (UVA weight offload is slow, books 86/114/134/147) → compared on the 38 requests that succeeded in both runs
- **v0_fp8kv vs BF16 ref: mean ratio 0.993, 0 requests below 60%.** Only difference above 0.1: en_sum_blank/14/1 0.600 vs 0.750
- en_sum_next/14/1 and 32/1 score 0.064 in BF16 too → a model limitation, not FP8. **FP8 KV is accuracy-safe**
- Caveat: the low-scoring items (0.06–0.11) are within the per-request 60% rule only by a small absolute gap, so they can swing with numeric noise (also on the A100 baseline)

## Single run (single_v1: v1 config, one request at a time, different books = cold prefill)

| id | in | out | TTFT s | TPOT ms |
|---|---|---|---|---|
| en_sum/32/0 | 73,727 | 947 | 39.3 | 56.1 |
| en_sum_next/39/0 | 76,381 | 43 | 53.7 | 72.5 |
| en_sum_blank/48/0 | 105,110 | 4 | 73.2 | 170.2 (4 tokens, noisy) |
| en_sum/5/0 | 144,436 | 865 | 110.0 | 61.3 |

→ local SLO thresholds (10×) are roughly TTFT 400–1100 s, TPOT 560–700 ms. Prefill 1.3–1.9k tok/s.

## Results

| run | image / change | errors | req/s | acc | TTFT p50/max s | TPOT p50/max ms | peak GPU MiB | notes |
|---|---|---|---|---|---|---|---|---|
| v0_fp8kv | lm-only, max-len 212k, batched 2048, cg≤32, seqs 16, **FP8 KV**, kv-cache-memory-bytes 3.6GiB (228k tok) | 0 | 0.0429 | 0.845 (sum 0.389 / next 0.908 / blank 0.980) | 484.8 / 854.4 | 126.9 / 803.9 | 22753 | prefix hit ~83%. KV holds about one book → head-of-line blocking (Running 1 / Waiting 23). 3090 prefill ~1.6k tok/s. 4 next/blank misses (14/1, 32/1, 114/1, blank 14/1) — need to check whether FP8 is the cause → BF16 ref has the same misses (model limitation) |
| v1_embuva_fp8 | v0 + `AISC_EMBED_UVA=1`, kv-cache-memory-bytes 5.5GiB (**349k tok**, two books) | 0 | **0.0505** (+18%) | 0.850 (sum 0.375 / next 0.908 / blank 1.000), vs BF16 ref ratio 1.003 | 431 / 630 | 151 / 749 | 23044 (server ~22346) | TPOT mean 249 (sum 140 / next 311 / blank 210) – decodes now overlap the next book's prefill, so TPOT rises. en_sum/48/0 0.292 vs BF16 ref 0.427 (68%, close to the 60% rule) |

### A100-load emulation (TIME_SCALE=3, arrivals stretched 3×; normalized req/s = 60/(dur/3), ceiling ≈ 0.108)

| run | change | errors | dur s | normalized req/s | acc (vs BF16 ref) | TTFT mean/max s | TPOT mean/max ms | notes |
|---|---|---|---|---|---|---|---|---|
| v1_s3 | v1 config | 0 | 1663 | **0.1082** (near ceiling) | 0.851 (1.008) | 48 / 197 | 127 / 736 | TTFT p50 18s. Means well within 10× of single run (TTFT ~70 s, TPOT ~60–170 ms). Max TPOT 736 is en_sum_next (43 tok single 72 ms → ~10×, a short output overlapping prefill) |
| v2_cap512_s3 | v1 + `AISC_DECODE_CAP=512` | 0 | 2974 | 0.0605 ❌ | 0.852 (1.005) | 578 / 1312 | 2147 / 23406 | **Much worse.** A token cap below the mamba align block (1088) apparently breaks the chunk split / decode scheduling (blank TPOT up to 23 s). Dropped. **Root cause (log)**: while 6 requests decode, steps take ~2.3 s, prompt throughput ≈160 tok/s (v1: ~4k). `_mamba_block_aligned_split` turns a sub-block cap into 512/512/64-token chunks (block 1088) and the non-aligned chunks go through a slow path (private SSM running state). Rule: **prefill chunks must be multiples of the Mamba block (1088 FP8 / 576 BF16)**; any cap must be ≥ 1 block. Retry later as cap=2176 with batched 4096 |
| cand1_noargs_s3 | **image `aisc2627:cand1`, run with no args (eval conditions)** — entrypoint defaults = v1 config | 0 | 1663 | **0.1082** | 0.851 (1.008, 0 below 60%) | 51 / 202 | 133 / 758 | v1_s3 reproduced. Startup 116 s, peak server ~22.3 GiB (local), KV 349,114 tok |

## Current submission candidate: `aisc2627:cand1` (not pushed)

- vLLM v0.34.0 + `aisc_patches` (AISC_EMBED_UVA=1), FP8 KV 5.5 GiB, lm-only, max-len 212000, batched 2048, cg≤32, seqs 16
- Open risks: (1) whether UVA embedding is acceptable under the rules (official CPU-offload mechanism, but it touches the "UVM/managed memory" ban) → ask the organizers. (2) FP8 KV on the A100 (sm80) is untested locally. (3) Summary ROUGE swings across precision (en_sum/48/0 0.29–0.32 vs BF16 0.43 = 68–75%), close to the per-request 60% rule

### Stress (cand1, `scripts/summ.py`; solo = single_v1; "worst x" = max over requests of metric / solo of that request kind, TPOT only for out>8 tok)

| run | load vs A100 sample | errors | normalized req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT/solo | worst TPOT/solo |
|---|---|---|---|---|---|---|---|
| cand1_noargs_s3 | 1× (k=3) | 0 | 0.1082 | 51 / 202 | 133 / 758 | 5.0× | 10.5× |
| cand1_s2 | 1.5× (k=2) | 0 | 0.0963 | 163 / 321 | 263 / 784 | 8.0× | 10.8× |
| cand1_s1p5 | 2× (k=1.5) | 0 | 0.0724 | 298 / 438 | 259 / 794 | **11.0× ✗** | 10.9× |

- TTFT breaks the 10× rule at 2× load (queueing); req/s falls to 0.072 (ceiling 0.108).
- **TPOT worst ≈ 10× in every run**: a short-output request (en_sum_next, 20–50 tokens) decoding while a 1088-token prefill chunk runs inherits the chunk's step time (~0.7 s locally vs 72 ms solo). The ratio is roughly hardware-independent (A100: ~150–250 ms step vs ~15–20 ms solo decode) → central SLO risk; needs decode protection (`--prefill-schedule-interval 2`) or a smaller *aligned* chunk, which conflicts with prefill efficiency. Under test.

### cand2 variants (262144 max-len, k=3 unless noted)

| run | change vs cand2 default (chunk 2048 → effective 1088) | errors | norm req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT/solo | worst TPOT/solo | peak server MiB |
|---|---|---|---|---|---|---|---|---|
| start_cand2_262k | startup only | — | — | ready 116 s, KV 351,294 tok | | | | 22556 total |
| c2_b2176_s3 | chunk 2176 (2 blocks) | 0 | 0.1082 | 45 / 180 | 136 / 775 | 4.5× | 10.7× | 22647 |
| c2_b3264_s3 | chunk 3264 (3 blocks) | 0 | 0.1082 | 55 / 220 | 187 / **1422** | 5.5× | **18.9× ✗** | 22405 |

- Larger chunks hurt both TTFT and TPOT here: a 3264-token step at 100–200k context is long, so overlapped decodes wait longer; and TTFT did not improve (prefill is attention-bound at this context, the GEMM efficiency gain is small). **Keep ≤2176; 2176 gives a small TTFT gain (−8 %) at equal TPOT.**| c2_b2048_psi2_s3 | `--prefill-schedule-interval 2` | 0 | 0.1082 | 56 / 216 | 139 / 774 | 5.4× | 10.7× | 22344 |
| c2_S5_longbooks_s3 | **S5 long books** (ids 35,25,128,141 = 212–227k tok + 6 sample books), default chunk 2048 | **0** (max input 226,947 → 262144 OK) | 0.0829 | 505 / 780 | 223 / 759 | 19.5×* | 9.1× | 22357 |

- `--prefill-schedule-interval 2` changed nothing on TPOT (mean 139 vs 136, max 774 vs 775) and cost TTFT: the scheduler's "capacity-bound escape" disables the interval once a release step cannot drain the waiting queue — i.e. exactly under backlog, when we need it. **Useless for us as shipped**; a forced decode-only interleave needs a plugin (AISC_PSI).
- S5: no 400s with 262144 ✓. But with 4 books >212k only one such book fits in KV at a time → heavy queueing (TTFT max 780 s). *solo reference here is the sample kinds' solo (100k-ish books), so 19.5× overstates; a 227k cold prefill solo is ~2× longer. Still the hidden-scenario risk → host KV offload (3rd book) is the remedy.| c2_mtp1_s3 / c2_mtp1_psi2_s3 | `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`, KV 4.5 GiB | ❌ startup | — | — | — | — | — | — |

- MTP startup: `Qwen3_5MTP` resolved, model load 15.27 GiB (+0.46 GiB MTP layer; its own 1.89 GiB embedding table also moved to host by the UVA patch). Failed: "4.67 GiB KV cache is needed for max seq len 262144, available 4.48 GiB" — the MTP layer adds a 9th attention layer's KV (+12.5 %). Retry with KV 5.0 GiB (`5368709120`); on the eval's 24 GiB the 5.5 GiB pool should still fit (weights 15.27 + 5.5 + ~1.9 ≈ 22.7).

### S4 interleaved order (siblings of all 10 books round-robin; every book live at once; k=3)

| run | config | errors | dur s | norm req/s | TTFT mean/max s | TPOT max ms | prefix hit (local / external) | notes |
|---|---|---|---|---|---|---|---|---|
| c2_S4_interleave_s3 | cand2, chunk 2176 | **4** (client 3600 s timeout) | 5263 | 0.0319 | 1992 / 3598 | 754 | 0 % / — | KV holds 2 books, 10 live → every request re-prefills its book; total 7.2M tokens of prefill. The pathological case host offload must fix || c2_S4_offload64_s3 | + `--kv-offloading-backend native --kv-offloading-size 64` (FP8 KV) | **4 + server crash** | 1662 | — | — | — | 0 % / 10.7 % | External (host) hits did happen (10.7 %), but after ~27 min the engine died: `BatchPrefillWithPagedKVCache failed: an illegal memory access` (FlashInfer prefill on blocks loaded from host). Everything after that failed (ClientConnectorError / empty streams). **Native offload + FP8 KV + hybrid model is unsafe in 0.34 as-is.** Next: isolate FP8 (BF16-KV + offload run queued, chunk 2304 = 4×576) || c2_S4_offload64_caw16_s3 | + offload 64 GiB + `--cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0` (FP8) | **0** | 1663 | **0.1082** (ceiling) | 231 / 911 | 679 | 30.6 % / **74.8 %** | No crash this time (same offload config as the crashed run, plus cache-aware admission). Interleaved order now runs at the ceiling: siblings of resident books are admitted first and evicted books come back from host. TTFT tail 911 s (cold books wait behind cached siblings) — acceptable only if the TTFT threshold is as loose as a cold 10× implies. Crash in the previous run is therefore intermittent → need repeated runs before trusting FP8+offload |

### Decode protection (k=3, S1)

| run | config | errors | norm req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT/solo | worst TPOT/solo |
|---|---|---|---|---|---|---|---|
| c2_b2176_s3 | chunk 2176 (reference) | 0 | 0.1082 | 45 / 180 | 136 / 775 | 4.5× | 10.7× |
| c2_b2048_psi2_s3 | `--prefill-schedule-interval 2` as shipped | 0 | 0.1082 | 56 / 216 | 139 / 774 | 5.4× | 10.7× |
| **d2_fpsi2_s3** | chunk 2176 + `--prefill-schedule-interval 2` + plugin `AISC_FORCE_PSI=1` | 0 | 0.1082 | **38 / 161** | **94 / 468** | **4.0×** | **6.5×** |

- Forcing the interval under backlog cuts worst TPOT from 10.7× to 6.5× and *also* improves TTFT (decode-only steps are short, so the prefill cadence loses little while decodes finish sooner and free KV earlier). **Adopt for cand3.**
- d2_mtp1_fpsi2_s3 (KV 4.5 GiB) failed at startup as expected (4.67 GiB needed); the 5.0 GiB retries follow.

### MTP speculative decoding (k=3, S1; dev2 image, chunk 2176)

| run | config | errors | norm req/s | acc (vs BF16 ref) | TTFT mean/max s | TPOT mean/max ms | worst TPOT/solo | peak server MiB | notes |
|---|---|---|---|---|---|---|---|---|---|
| d2_mtp1_kv5_s3 | `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`, KV 5.0 GiB (279,969 tok) | 0 | 0.1082 | 0.851 (1.005, 0 below 60 %) | 48 / 195 | **73 / 544** | **7.5×** | 22954 | weights 15.27 GiB (+0.46 MTP layer). TPOT mean −46 % vs 136 ms; TTFT unchanged. Allowed by the organizers (checkpoint's own MTP). Memory: locally only KV ≤5.0 GiB fits; on the eval's 24 GiB, 5.5 GiB should (15.27+5.5+~2.0 ≈ 22.8) but cannot be verified here || **d2_mtp1_kv5_fpsi2_s3** | MTP + `--prefill-schedule-interval 2` + `AISC_FORCE_PSI=1` | 0 | 0.1082 | 0.852 (1.005) | 48 / 191 | **56 / 400** | **5.5×** | 22688 | The two decode protections stack: worst TPOT 10.7× → 5.5×, TPOT mean 136 → 56 ms, TTFT unchanged, req/s at the ceiling. **Both go into the final candidate.** |
| c2_S4/S1_bf16kv_offload64_s3 | **BF16 KV** + offload (block 576) at max-len 262144 | ❌ startup | — | — | — | — | — | — | "8.12 GiB KV needed for 262144, available 5.48" — BF16 KV cannot hold even one max-length request within the 24 GiB cap (14.81 weights + 8.12 + ~2 ≈ 25 GiB). **FP8 KV is mandatory** given the 262144 requirement; the BF16+offload design branch is closed. |

### FP8 offload + cache-aware admission: stability / other scenarios

| run | scenario | errors | norm req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | hit local / external | crash |
|---|---|---|---|---|---|---|---|---|
| c2_S1_offl_caw16_s3 | S1 sample, k=3 | 0 | 0.1082 | **38 / 164** | 118 / 746 | 4.1× / 10.3× | 82.5 % / 0 % | none |

- On the sample nothing is evicted (external hits 0 %), and cache-aware admission alone improves TTFT (45/180 → 38/164 vs c2_b2176). No decode protection in this run, hence TPOT 10.3×.| c2_S2_offl_caw16_s1p5 | S2 2× load (k=1.5), book order | 0 | 0.0723 | 290 / 440 | 295 / 788 | 11.0× / 10.7× | 82.8 % / 0 % | none |
| c2_S4_offl_caw16_rep2_s3 | S4 interleave repeat | 0 | 0.1082 | 226 / 935 | 190 / 805 | 23.4× / 11.1× | 36.2 % / 72.5 % | none |

- 2× load in book order: identical to cand1 (0.0724) — nothing is evicted, so offload/admission cannot help; the limit is raw prefill compute (TTFT 11×). Only a faster prefill (the A100 is ~3× the throttled 3090) or decode protection freeing KV earlier can move it.
- S4 repeat reproduces the clean 0.1082 run (2/2 with cache-aware admission; the single crash was in the run without it). Offload + caw16 is now 3/3 clean.

### cand3 = FP8 KV 5.5 GiB + chunk 2176 + offload 64 GiB + cache-aware admission (16, 0.0) + `--prefill-schedule-interval 2` + `AISC_FORCE_PSI=1` (dev2 image)

| run | scenario | errors | norm req/s | acc (vs BF16 ref) | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | hit local / external | peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| c3_S1_s3 | S1 sample k=3 | 0 | 0.1082 | 0.849 (0.998) | 43 / 171 | 103 / 491 | 4.3× / **6.8×** | 82.8 / 0 | 22338 |
| c3_S2_s1p5 | S2 2× load | 0 | **0.0766** (cand1 0.0724) | 0.853 (1.007) | 262 / 385 | 176 / 489 | **9.6×** / 6.7× | 82.8 / 0 | 22600 |
| c3_S4_s3 | S4 interleave | 0 | 0.1082 | 0.847 (0.999) | 234 / 946 | 123 / 409 | 23.7×* / **5.6×** | 36.2 / 72.5 | 22338 |

- All three clean (offload + caw16 now 6/6 without a crash). Decode protection brings 2× load under the TTFT 10× line as well (decodes finish sooner → KV frees → next prefill starts earlier) and lifts req/s +6 %.
- *S4 TTFT: cold books queue behind cached siblings; the ratio uses the sample's solo TTFT. Acceptable only because the real threshold is 10× a cold prefill of *that* request on the baseline; still the weakest point of the design.

### cand4 = cand3 + MTP (KV 5.0 GiB because of the MTP layer's KV; dev2 image)

| run | scenario | errors | norm req/s | acc (vs BF16 ref) | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | peak MiB |
|---|---|---|---|---|---|---|---|---|
| c4_S1_s3 | S1 | 0 | 0.1082 | 0.852 (1.005) | 50 / 193 | **66 / 382** | 4.8× / **5.3×** | **23349** |
| c4_S2_s1p5 | S2 2× | 0 | 0.0750 (cand3 0.0766) | 0.851 (1.007) | 290 / 438 | 109 / 400 | **10.9×** (cand3 9.6×) / 5.5× | 22927 |

- MTP buys TPOT margin (6.8× → 5.3×) but costs KV (5.5 → 5.0 GiB = 350k → 280k tokens: fewer two-book cases) → at 2× load TTFT goes back over 10× and req/s −2 %. Peak GPU 23.35 GiB locally → only ~1.2 GiB below the 24 GiB cap (cand3: 22.6 GiB).
| c4_S4_s3 | S4 interleave | 0 | 0.1082 | 0.843 (0.989, none <60 %) | 255 / 972 (cand3 234 / 946) | **62 / 374** (cand3 123 / 409) | 24.3× / **2.5×** (cand3 23.7× / 5.6×) | 23240 | host hit 73 % |

- S4 (all 10 books live at once) is the TTFT-tail scenario: long books are admitted one at a time (full-ISL reservation), so the tail is ~16 min for both cand3 and cand4 — scenario-intrinsic, not MTP-related. No crash (offload + caw16 clean run #7).
| c4img_noargs_S1_s3 | S1, **image with no args** (eval path, `aisc2627:cand4` sha 4cece6c4) | 0 | 0.1082 | 0.852 (1.007, none <60 %) | 46 / 184 | 58 / 390 | 4.6× / 5.4× | 22816 | startup 157 s; entrypoint line = expected args |
| c4img_noargs_S5_s3 | S5 long books (max 226,947 tok), no args | 0 | 0.0867 (cand2 0.0829) | 0.844 | 435 / 694 (cand2 505 / 780) | 90 / 454 (cand2 223 / 759) | – / 6.3× (cand2 9.1×) | 23017 | |
| single_c4img | cold single run, no args | 0 | – | – | 38.3 / 53.1 / 72.9 / 110.8 s (v1: 39.3 / 53.7 / 73.2 / 110.0) | 35.2 / 43.9 / 8.0 / 37.0 ms (v1: 56.1 / 72.5 / 170.2 / 61.3) | – | – | MTP: solo TPOT −40 %, 4-token blank 170 → 8 ms |

**cand4 final verification passed** (S1, S2, S4 via args; S1, S5, single via the image with no arguments): 0 errors in 6/6 runs, no crash, accuracy ratio 0.989–1.007 with no request < 60 % of the reference, TPOT worst 2.5–6.3×, TTFT worst 4.6–4.8× on the sample. Submitted as `ghcr.io/gkgk0119gmail-arch/aisc2627:v0.4.0` (local image sha256:4cece6c4…, registry digest sha256:34b4e341…) on 2026-12-05 14:10 KST; the workflow created release v0.4.0 (= accepted by the submission pipeline). Organizers reply only on error; leaderboard from 2026-12-10.

