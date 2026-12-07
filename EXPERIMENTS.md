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

### 2× load (S2, k=1.5): is TTFT limited by KV / admission or by compute?

| run | change vs cand4 | errors | norm req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | peak MiB |
|---|---|---|---|---|---|---|---|
| c3_S2_s1p5 | no MTP, KV 5.5 | 0 | 0.0766 | 262 / 385 | 176 / 489 | 9.6× / 6.7× | 22.6 G |
| c4_S2_s1p5 | (cand4) | 0 | 0.0750 | 290 / 438 | 109 / 400 | 10.9× / 5.5× | 22.9 G |
| c4_mns12_S2_s1p5 | `--max-num-seqs 12` | 0 | 0.0734 | 297 / 461 | 115 / 400 | 11.5× / 5.5× | 23291 |
| c4_kv5p25_S2_s1p5 | KV 5.25 GiB | 0 | 0.0744 | 287 / 439 | 118 / 561 | 11.0× / 5.6× | 22614* |

\* idle GPU 1.17 GiB during that run (another process), so the server peak is not comparable. Accuracy ratio 1.007 both, none < 60 %.

**Conclusion**: neither fewer concurrent sequences nor more KV moves 2× load — all four runs sit at 0.073–0.077 req/s with TTFT max ≈ 385–460 s. At 2× the server is **prefill-compute-bound** (books arrive faster than they can be read); KV/admission are not the limiter. The only remaining lever for TTFT is prefill throughput per step → larger block-aligned chunk (3264 = 3 × 1088) now that MTP + forced PSI leave TPOT margin (5.5× vs the 18.9× seen with 3264 before those two). Queued: c4_b3264 S1 / S2.
| c4_b3264_S1_s3 | chunk 3264 (S1, k=3) | 0 | 0.1082 (=) | 49 / 202 (cand4 50 / 193) | 68 / 482 (cand4 66 / 382) | 5.0× / 6.6× (cand4 4.8× / 5.3×) | 23024 |

- 3264 at 1× load: no TTFT gain (mean 49 vs 50 s), TPOT worst 5.3× → 6.6×, acc ratio 0.995. Decision waits for the 2× run (c4_b3264_S2_s1p5, running).
| c4_b3264_S2_s1p5 | chunk 3264 (S2 2×, k=1.5) | 0 | 0.0760 (cand4 0.0750) | 278 / 424 (cand4 290 / 438) | 140 / 576 (cand4 109 / 400) | 10.6× / 6.5× (cand4 10.9× / 5.5×) | 23044 |

- **3264 rejected (final)**: at 2× TTFT −4 % (below the 5 % bar) for TPOT worst +1.0× and acc ratio 0.993. Keep 2176. The 2× TTFT wall is the GPU's prefill rate itself; on the eval A100 the same wall sits at ~2× the sample load, which the sample shape (0.1 req/s) does not reach.

### Robustness scenarios on the cand4 image (no args)

| run | scenario | errors | norm req/s | acc (ratio) | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | peak MiB |
|---|---|---|---|---|---|---|---|---|
| c4img_S6_burst12_s3 | S6: 12 requests at t=0, then Poisson | 0 | 0.1082 | 0.851 (1.005) | 71 / 321 | 62 / 420 | 8.0× / 5.8× | 22802 |

- Burst of 12 (2 whole books at once): the last of the burst waits 321 s (8.0× its solo TTFT) — still within 10×; TPOT unaffected. Admission (cache-aware window) keeps siblings together, no crash (offload clean run #11).
| c4img_S7_short15_s3 | S7: 15 books ≤ 89k tok, rate 0.2 (2× arrivals), 90 req | 0 | **0.2156** (= arrival ceiling) | 0.874 | 32 / 102 | 99 / 471 | 2.6× / 4.0× | 23074 |

- Short books at twice the arrival rate run at the ceiling with wide SLO margin (hit rate 81.5 %). So the 2× wall measured on S2 is specifically about *long* books (prefill time per book ≈ inter-arrival time), not about request rate per se.
| c4img_S1shuffle_s3 | S1 requests in random order (all 10 books interleaved) | 0 | 0.1082 | 0.845 (0.993) | 297 / 869 | 126 / 826 | 19.9× / 4.5× | 22816 | GPU hit 55 %, **host hit 46 %** |

- Random order ≈ S4 (every book live at once): TTFT tail 869 s like S4's 972 s, 0 errors, no crash (offload clean run #13). Host offload carries almost half the prefix hits here. This does not isolate the sibling-order (Marconi checkpoint) question → added `ORDER=withinbook` (books in sample order, siblings shuffled inside each book); queued.
| c4img_S4_s3_rep2 | S4 interleave, repeat on the image | 0 | 0.1082 | 0.843 (0.989) | 260 / 980 | 64 / 373 | 24.5× / 2.6× | 22826 | host hit 73 %, identical to c4_S4_s3 |

- Offload + cache-aware admission: **14 clean runs, 0 crashes** since the one crash without admission control. S4 reproduces to within 1 % (deterministic scheduler + greedy/MTP).
| c4img_S1withinbook_s3 | S1, books in order but the 6 siblings shuffled (9/10 books: a next/blank arrives before the summary) | 0 | 0.1082 | 0.849 (1.002) | 68 / 215 | **139 / 948** | 4.0× / 4.3× (out>8) | 23270 | GPU hit 80 % (vs 82 %) |

- Sibling order does **not** break prefix/SSM reuse (hit 80 % vs 82 %, 0 errors). What changes is *which* request decodes next to a cold prefill: per kind, blank TPOT mean 38 → 259 ms, max 174 → **948 ms** (5.6× its 170 ms solo; summ.py excludes out ≤ 8). Mechanism: a 4-token answer that arrives first for a book decodes its 3 intervals right after its own cold prefill, interleaved with the next book's prefill chunks, so each interval ≈ one 2176-token prefill step (~450 ms on the 3090, ~150 ms on the A100). The official client always sends the summary first, so the sample-order number (174 ms, 1.0×) is the expected one; this is the robustness bound. Worst-case lever if the organizers ever report a TPOT failure: chunk 1088 (halves the prefill step, ~8 % TTFT cost) — queued as a measurement, not adopted.

### Load curve of the cand4 image (sample shape, arrival rate scaled)

| load | run | errors | norm req/s (ceiling) | TTFT mean/max s | worst TTFT / TPOT | acc ratio |
|---|---|---|---|---|---|---|
| 1× | c4img_noargs_S1_s3 | 0 | 0.1082 (0.108) | 46 / 184 | 4.6× / 5.4× | 1.007 |
| 1.5× | c4img_S2_s2 | 0 | **0.0967** (0.162) | 176 / 338 | **8.4×** / 5.7× | 1.007 |
| 2× | c4_S2_s1p5 | 0 | 0.0750 (0.216) | 290 / 438 | 10.9× / 5.5× | 1.007 |

- The server saturates between 1× and 1.5× of the sample rate (long books: ~1 book-read per inter-arrival). TTFT ratio crosses 10× between 1.5× and 2×. The ordering patch (AISC_SJF) targets exactly this band.

### Urgency-ordered admission (AISC_SJF, dev3) — A/B at 2× load

summ.py now also prints a **size-aware** worst TTFT ratio: TTFT / est_solo(prompt_len), est_solo fitted on our cold single runs (39 s @73.7k, 73 s @105k, 110 s @144k → 0.283·k + 0.00334·k², k = ktokens). The per-kind ratio over-penalises long books (S5 17.4× by kind is 6.9× size-aware) and is what the organizers' per-request solo baseline actually scales with.

| run | order | errors | norm req/s | TTFT mean/max s | worst TTFT size-aware (by kind) | TPOT worst | hit % | prefill tokens |
|---|---|---|---|---|---|---|---|---|
| c4_S2_s1p5 | FCFS (cand4) | 0 | 0.0750 | 290 / 438 | **10.0×** (10.9×) — en_sum/134 (71k) waited 370 s | 5.5× | 82.8 | 1.238 M |
| d3_sjf_S2_s1p5 | urgency | 0 | 0.0702 | 310 / 522 | **9.0×** (13.0×) — en_sum/134 331 s; en_sum/114 (100k) 522 s = 8.5× | 4.8× | 82.8 | 1.238 M |

- Same prefill work and hit rate → no duplicated prefill; the ordering only moves who waits. Worst size-aware ratio improves 10.0× → 9.0× (the binding request is always the *shortest cold book*, as the model predicts). Cost: the longest books are pushed to the end, so the run's tail is longer → measured req/s −6 % in a 60-request run (work-conserving, so a long continuous eval would not lose throughput; a short one would). Pending: S1 (no regression?) and S4 (no starvation/timeouts) before deciding.
| d3_sjf_S1_s3 | urgency, **1× load** | 0 | 0.1082 (=) | 55 / 211 (FCFS 46 / 184) | 5.4× (FCFS 4.7×) | **5.8×, max 957 ms** (FCFS 5.4×, 390 ms) | – | – |

- At 1× the urgency order is a pure loss: req/s unchanged (ceiling), but TTFT mean +20 %, worst ratio 4.7× → 5.4×, and a 957 ms TPOT spike (a short answer decoding next to a cold prefill that FCFS would have placed differently). At 2× it buys 1× of TTFT ratio for −6 % req/s in a short run. The expected eval load is the sample's (0.1 req/s), so **not adopted**; kept as `AISC_SJF=1` (off by default) = the documented lever if the organizers' feedback ever shows a TTFT failure at high load. S4 pending (starvation check only).
| d3_sjf_S4_s3 | urgency, **S4 interleave** | 0 | 0.1082 (=) | **213 / 1057** (FCFS 255 / 972) | **13.6×** size-aware (FCFS 22.8×) | 3.6× (FCFS 2.5×) | 22811 | no starvation: longest book waits 1057 s but at 5× its solo |

- Where there *is* a backlog of cold books (S4, S2) the urgency order cuts the binding ratio hard (22.8× → 13.6×, 10.0× → 9.0×) with the same req/s; where there is none (S1) it only shuffles siblings and costs margin. → Next: **gate it** — FCFS until some cold waiting request is already near the SLO (wait / est_solo ≥ G, est_solo = cold tokens / online prefill-rate estimate), then urgency order. dev4, `AISC_SJF=1 AISC_SJF_GATE=4`.

### Chunk 1088 (= 1 Mamba block) as a short-output-TPOT fallback — measurement

| run | order | errors | norm req/s | TTFT mean/max s | size-aware worst TTFT | TPOT mean/max ms | blank TPOT mean/max ms |
|---|---|---|---|---|---|---|---|
| c4img_noargs_S1_s3 (2176) | sample | 0 | 0.1082 | 46 / 184 | 4.7× | 58 / 390 | 38 / 174 |
| c4_b1088_S1_s3 | sample | 0 | 0.1082 | **75 / 230** | 5.9× | 68 / 432 | 67 / 432 |
| c4img_S1withinbook_s3 (2176) | within-book shuffle | 0 | 0.1082 | 68 / 215 | 5.3× | 139 / 948 | 259 / 948 |
| c4_b1088_S1withinbook_s3 | within-book shuffle | 0 | 0.1082 | 87 / 260 | 5.8× | 100 / 437 | 185 / 437 |

- 1088 halves the worst blank TPOT only in the shuffled order (948 → 437 ms) and makes it *worse* in the official order (174 → 432 ms), while TTFT mean rises 46 → 75 s (+63 %: twice the steps, each with fixed per-step overhead and a half-empty Mamba chunk). **Rejected, also as a fallback.** 2176 stays; the short-output TPOT exposure is accepted for the official request order (1.0× there).

### Memory headroom lever: `--max-cudagraph-capture-size 16` (S1, k=3)

| run | capture | errors | norm req/s | TTFT mean/max s | TPOT mean/max ms | worst TTFT / TPOT | server peak MiB |
|---|---|---|---|---|---|---|---|
| c4img_noargs_S1_s3 | 32 | 0 | 0.1082 | 46 / 184 | 58 / 390 | 4.7× / 5.4× | 22816 |
| c4_cg16_S1_s3 | 16 | 0 | 0.1082 | 51 / 197 | 64 / 405 | 5.0× / 5.6× | 22793 |

- No measurable memory saving (−23 MiB, inside the ±0.5 GiB sampling noise) and slightly worse latency → keep 32. Per the user's decision (2A) the memory configuration stays as is until the organizers' feedback.

### Gated urgency admission

| run | gate | load | errors | norm req/s | TTFT mean/max s | size-aware worst TTFT | TPOT mean/max ms | note |
|---|---|---|---|---|---|---|---|---|
| c4img_noargs_S1_s3 (13:00) | – (FCFS) | 1× | 0 | 0.1082 | 46 / 184 | 4.7× | 58 / 390 | |
| c4_cg16_S1_s3 (21:00, FCFS, cg16) | – | 1× | 0 | 0.1082 | 51 / 197 | 5.0× | 64 / 405 | evening runs are ~8 % slower (thermal drift) |
| d3_sjf_S1_s3 | none (always on) | 1× | 0 | 0.1082 | 55 / 211 | 5.4× | 88 / 957 | |
| d4_gsjf_S1_s3 | wait ≥ 4× est. solo (v1) | 1× | 0 | 0.1082 | 54 / 209 | 5.4× | 81 / 890 | = ungated → **gate v1 broken** |

- Gate v1 bug: the online prefill-rate estimate divided this step's tokens by the *previous* step's duration; with decode-only steps in between (PSI 2) the rate came out ~20× too high, est. solo ~20× too small, so the gate was always open. Also, a timing-based gate would have needed a per-hardware calibration anyway. d4 S2/S4 and the first soak queue were cancelled.
- **Gate v2 (cand5 image, sha 7c47df96)**: hardware independent — urgency order only while ≥ 3 *different cold books* wait in the admission window (book = hash of prompt tokens 2048–2112); books ordered by wait/size of their oldest request, arrival order inside a book; cached-prefix requests first as upstream; any exception → permanent fallback to upstream order. Unit-tested on a fake queue (3 cold books → short book first; 2 → upstream order). Activation is logged (`[aisc] sjf: urgency order ON`).
- Running back to back: ab_c4_S1_s3 (FCFS baseline) → ab_c5_S1_s3 → ab_c5_S2_s1p5 → ab_c5_S4_s3 → soak 3 × (S1, S4) on cand5.

Back-to-back A/B, gate v2 (22:00–23:00, no args, images cand4 / cand5):

| run | image | load | errors | norm req/s | TTFT mean/max s | size-aware worst TTFT | TPOT mean/max ms | blank TPOT mean/max | gate activations | acc ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| ab_c4_S1_s3 | cand4 (FCFS) | 1× | 0 | 0.1082 | 48 / 188 | 4.8× | 61 / 415 | 35 / 184 | – | 1.005 |
| ab_c5_S1_s3 | cand5 (gate v2) | 1× | 0 | 0.1082 | 52 / 205 | 5.3× | 62 / 418 | 36 / 178 | **0** | 1.005 |

- At 1× the gate never opened (0 activations) → the admission order is upstream's; TPOT and the blank-answer TPOT are identical to the baseline (the 890–957 ms spikes of the ungated versions are gone). The TTFT difference (+4 s mean) is inside the run-to-run spread of the same FCFS config today (mean 46–51 s, max 184–197 s over four runs; this run also had +400 MiB of foreign GPU memory in use). **1× criterion passed.**
| ab_c5_S2_s1p5 | cand5 (gate v2) | 2× | 0 | 0.0708 (FCFS 0.0750) | 326 / 534 (FCFS 290 / 438) | **8.9×** (FCFS 10.0×, ungated 9.0×) | 117 / 443 (ungated 168 / 841) | – | 7 | 1.007 |
| ab_c5_S4_s3 | cand5 (gate v2) | S4 | 0 | 0.1082 | 216 / 1057 (FCFS 255 / 972) | **13.6×** (FCFS 22.8×) | 68 / 276 | – | 2 | 0.995 |

**Gate v2 verdict: passed all three criteria** — 1× identical order (0 activations), 2× binding TTFT ratio 10.0× → 8.9× without the TPOT spike of the ungated version, S4 22.8× → 13.6×; 0 errors, no crash, accuracy unchanged. Cost: at 2× the long books finish last, so a short run's measured req/s is −5.6 % (work-conserving: same prefill tokens). cand5 (image sha256:7c47df96…) = submission candidate for 2026-12-06 per the user's decision; overnight soak 3 × (S1, S4) on the same image is running.

### Overnight soak of cand5 (no args, image sha256:7c47df96…)

| run | scenario | errors | crash | norm req/s | TTFT mean/max s | size-aware worst TTFT | TPOT mean/max ms | gate on | acc ratio (<60 %) |
|---|---|---|---|---|---|---|---|---|---|
| soak_c5_S1_1 | S1 | 0 | 0 | 0.1082 | 50 / 197 | 5.1× | 62 / 416 | 0 | 1.005 (0) |
| soak_c5_S4_1 | S4 | 0 | 0 | 0.1082 | 221 / 1048 | 13.3× | 71 / 272 | 2 | 0.992 (0) |
| soak_c5_S1_2 | S1 | 0 | 0 | 0.1082 | 50 / 196 | 5.0× | 60 / 392 | 0 | 1.005 (0) |
| soak_c5_S4_2 | S4 | 0 | 0 | 0.1082 | 219 / 1048 | 13.3× | 72 / 289 | 2 | 0.992 (0) |
| soak_c5_S1_3 | S1 | 0 | 0 | 0.1082 | 48 / 191 | 4.9× | 60 / 403 | 0 | 1.004 (0) |
| soak_c5_S4_3 | S4 | 0 | 0 | 0.1082 | 213 / 1052 | 13.4× | 63 / 225 | 2 | 0.997 (0) |

- Soak: 6/6 clean (0 errors, 0 crashes, fail-safe never triggered), S1 repeats within 2 s of each other, S4 identical. Together with the A/B runs cand5 has 9 clean runs; host offload + cache-aware admission now 25+ clean runs since the single crash.
- **Submitted `ghcr.io/gkgk0119gmail-arch/aisc2627:v0.5.0`** = cand5 (local image sha256:7c47df96…, registry digest sha256:8fdbed1b…) on 2026-12-06 03:01 KST (user decision 1A, confirmed again at 02:30); the workflow created release v0.5.0. GPU experiments and the hourly loop were stopped afterwards at the user's request.


### 2026-12-06 — where does prefill time go? (profiling round for the next development phase)

**Torch profiler, cand5 image, one cold 117k-token book (en_sum/86/0), two 4 s windows** (3090 at ~630 MHz; GPU 100 % busy, no idle gaps):

| window | GEMM (cutlass bf16 256×128) | attention (FlashInfer prefill, FP8 KV) | GDN + conv1d | other |
|---|---|---|---|---|
| early (ctx ≈ 10–20k) | 69 % | 26 % | 1.7 % | 2.8 % |
| late (ctx ≈ 90–100k) | 39 % | **59 %** | 0.9 % | 1.4 % |

→ prefill = GEMM + attention (99 %). GDN kernels, norms, sampler and memcpy are negligible. GEMMs already run at ~70 TF/s, near this card's peak. **Attention over the long context is the only large lever left**. On the A100 its share is probably higher: GEMMs gain more from the A100 than an FP8-dequant attention kernel does.

**Attention microbench** (one chunk of 2176 queries vs a paged context; 16 q / 4 kv heads, d = 256):

| ctx | FlashInfer FP8 KV (shipped) | FlashInfer BF16 KV | FA2 BF16 paged | FP8→BF16 dequant of the whole ctx |
|---|---|---|---|---|
| 18k | 12.9 ms (48 TF/s) | 10.2 ms | 11.3 ms | 0.2 ms |
| 67k | 48.9 ms | 41.2 ms | 42.5 ms | 0.8 ms |
| 133k | 97.9 ms | 82.9 ms | 85.0 ms | 1.6 ms |
| 198k | 147.8 ms (47.5 TF/s) | 124.9 ms (56 TF/s) | 129.4 ms | 2.5 ms |

- **The FP8 path costs +15–18 % on this card.** On the 3090, the in-kernel FP8→BF16 conversion is an integer/ALU cost. The A100 has a similar ALU rate but ~4× the tensor rate, so the overhead is likely relatively larger there (unmeasured).
- Exact workaround tried: dequantize segments to BF16 and run FlashInfer ragged + LSE merge (max err 6e-5). It gives −10…−13 % at 67k but only −3 % at 198k, and becomes slower with large segments. **Too small to justify an attention-path change without A100 numbers.**

**Prompt-lookup (n-gram) speculation, simulated on the BF16 reference outputs** (n = 3, k = 16 draft tokens):
- en_sum_next: 6.1 tokens/step; these answers are verbatim book sentences.
- en_sum: 1.08; summaries paraphrase, and MTP's ~1.8 is better.
- en_sum_blank: 1.0; 3-token answers.
- Decode volume is ~90 % summaries, so this does not affect throughput. It would only help the short "next" answers. Not pursued.

### 2026-12-07 — attention lab: real tensors, which approximations survive

Dev-only instrumentation `aisc_patches/lab.py` (`AISC_ATTN_DUMP`) saved the prefill attention inputs (query chunk, the request's FP8 K/V pages, kernel output) of all 9 attention modules (8 layers + MTP) for book 86 at ctx 30k and 100k (`results/attn_dump`, 3 GB). Offline recomputation matches the kernel output to 0.2 % (layout understood: kernel pages are 64 tokens, `[page, kv_head, 64, K‖V]`).

| idea | result on real tensors (ctx 100k, rel. output error per head, mean over heads) | verdict |
|---|---|---|
| yardstick: FP8-like noise on K (what FP8 KV already costs) | 0.3–1.8 % | reference |
| INT8 Q·Kᵀ (per-token scales, keys centred per head) | 0.15–1.1 %, always below the yardstick | viable |
| INT8 Q·Kᵀ + INT8 P·V (P per row×256-key block, V per block×channel, lost mass re-added × block-mean V) | 0.3–1.2 %, at or below the yardstick | viable |
| block-sparse prefill (drop key blocks with < 1e-3 mass, 64-query × 64-key pairs) | keeps 30–40 % of pairs per head but drops up to 37 % of a row's mass; 1.3–3.7 % error | rejected |
| near/far (exact near blocks + mean-field far blocks, per kv-head group) | 60–70 % of pairs must stay exact for ~1 % error; at 10–17 % kept the error is 5–10 %; estimated-mass selection is worse | rejected |

- Attention over a 100k-token book is **diffuse** (mean top-1 probability 0.08–0.34). There is no usable sparsity, so every sparse / hierarchical scheme is out. The next/blank tasks are verbatim retrieval, which makes these schemes doubly unsafe.
- FlashInfer `fixed_split_size` / `disable_split_kv`: default is fastest (others +2…+15 %).

**Literature check (sub-agent, sources in the session log):**
- FlashInfer ≥ 0.7.0 dequantizes each FP8 K/V tile to BF16 once per CTA (query tile × key tile), i.e. still once per query tile. Published slowdown of FP8 vs BF16 prefill at head_dim 256: 1.42–1.46× on SM120 (flashinfer issue 7544). An open upstream PR (9515) that pre-widens FP8 once per call matches BF16 within 2 %. No A100 numbers exist.
- FlashAttention-2 forward on the A100: ~190–200 TFLOP/s at head_dim 128 (63 % of peak).
- SageAttention v1 (INT8 QKᵀ + FP16 PV) vs FA2: **1.37× on the A100**, 1.97× on the 3090. Local INT8 speedups will overstate the A100 gain.
- No existing kernel combines INT8 MMA + paged/quantized KV + LLM long-context prefill on Ampere.

**Plan derived from this:**
1. `AISC_ATTN_BF16=1` (`aisc_patches/attn_seg.py`, written, untested): dequantize the request's FP8 pages once per layer and chunk into a BF16 scratch segment, run the stock FlashInfer BF16 kernel per segment, merge by log-sum-exp. Exact. Local gain expected small (FP8 costs +15–18 % here); A100 gain unknown, 1.0–1.45× of attention by the published FP8 penalty.
2. INT8 kernel prototype (`scratchpad/attn/i8attn.py`, Triton): to be benchmarked; rule status of INT8 activations is unanswered by the organizers.
3. Host KV cache size: one offload row = 20.05 MB per 1088-token block → 64 GiB ≈ 3.7M tokens ≈ 25 books. shm limit is 512 GiB (organizers), so a larger store is possible if the hidden scenario revisits books.

### 2026-12-07 — compute only what is observed; exact attention; tokenization; where QPS ties are decided

**Not yet logged from the attention lab (12-06/07):**
- MTP draft length, solo TPOT (book 32 / book 5): k=1 37.1 / 38.5 ms, **k=2 34.0 / 35.6 ms (−8 %)**, k=3 36.6 / 36.0 ms → kept k=1 (k=2 marginal; reconsider for tail latency, see below).
- INT8 Triton attention prototype (`scratchpad/attn/i8attn.py`): 1.43× vs FlashInfer FP8 locally, but ALU-heavy; SageAttention v1 gets only 1.37× on the A100 (1.97× on the 3090) → deprioritized.
- `AISC_ATTN_BF16` in-server verify (single cold requests, books 32/5/86/134): rel. diff 2.1e-3 vs the stock kernel (= BF16 rounding of the stock result; fp32 merge, a BF16 merge gave up to 4.3e-3), 1.05–1.19× faster per call; the paged BF16 kernel on trivially indexed scratch pages is ~10 % faster than the ragged one.

**Dead-computation elimination (`aisc_patches/dce.py`, `AISC_DCE=1`).** Of a non-final prompt token, the future observes only its K/V (computed from layer *inputs*) and the GDN states. Two attention kernels per chunk produce outputs nobody exact needs:
1. *Level 1 (exact):* the MTP head's attention on non-final prompt chunks. vLLM runs the head there with K=0 drafts "only to keep the drafter KV in sync"; the KV write happens before the kernel, the kernel output is discarded.
2. *Level 2 (main model exact, drafts approximate):* the last main layer's (31) attention on chunks ending > `AISC_DCE_L31` (4096) tokens before the prompt end. Its output feeds only the MTP head's K/V of those tokens.
   The scheduler hook records "prompt tokens left after this chunk" keyed by sequence length; the builder hook swaps in a wrapper whose `run()` writes zeros for dead (layer, chunk) pairs.
- Book 48 single request (cand5 + lab plugin): output identical with level 1 (sha equal, acceptance 0.726 both). Level 2: acceptance 0.726 → 0.714, output differs by one token at the end (spec-decode batch shapes change BF16 numerics; same class of difference as any acceptance change).

**Run-time A/B on one server, clock-normalized** (`scratchpad/lab2.sh` + `mode_ab.py`; mode words in a mounted file switch the patches per request; prefix cache reset between requests; no host offload). The 3090's SM clock drifts 570–1800 MHz under load, so wall time varies ±40 % between identical runs; prefill is compute-bound, so GPU cycles = TTFT × mean SM clock (sampled every 50 ms) are stable (sd ≤ 1 %, except the first run at a high clock). Book 48 (105k tokens) cold prefill, 3 rounds, order alternated:

| mode | Gcycles (mean of 3) | vs base |
|---|---|---|
| base (cand5) | 79.4 (75.7 / 81.6 / 80.8) | 1.000 |
| bf16 (dequant-once) | 74.5 | 0.939 |
| dce1 + dce2 | 73.0 | 0.919 |
| **bf16 + dce1 + dce2** | **69.1** | **0.871** |

→ −13 % prefill at 105k on the 3090 (exact for the main model). The share of attention grows with context and the A100's FP8 dequantization penalty is expected to be larger (tensor:ALU ratio), so this is likely a lower bound for long books on the A100.

**Decode profile (book 32, solo, cand5).** py-spy: 86 % of the engine thread sits in `FlashInferMetadataBuilder.build` at `seq_lens.cpu()` = waiting for the GPU (GPU-bound, ~0.5 ms between steps). In-process timers (`lab.py`, `AISC_STEP_PROF` / `AISC_LAYER_PROF`): step = forward 47.5 ms + sample/propose 9–12 ms (MTP propose 5–6 ms); forward: 24 GDN layers 30.9 ms (core 8.9, MLP 17.2), 8 attention layers 14.3 ms (attention module 7.0, of which kernels 3.9 for 9 calls), lm_head ~2.5 ms. Decode is weight-bandwidth bound; small-M GEMMs reach ~700 GB/s in a microbench, ~420 GB/s in-server (clock throttling). Nothing structural to win on the decode side.

**Where QPS ties are decided.** `req_throughput = round(ok / (max(done) − start), 4)`. A system that keeps up has QPS = N / (last arrival + tail of the last request). The sample: 60 / (554.0 + tail) → 0.1083 for tail < ~0.27 s, 0.1082 up to ~0.8 s. In our S1 runs the last request is `en_sum_blank/147/1` (cached prefix, 4 output tokens), tail 1.2 s locally. The generator orders each book's requests summary → next × 3 → blank × 2, so the last request of any run of this generator is a blank of the last book. Its latency = API tokenization (0.25 s CPU for a 500k-char prompt!) + prefill of the uncached suffix (≤ 1087 + ~100 tokens, the hybrid cache hits only at 1088-token blocks) + 2–3 decode steps.

**Tokenization reuse (`aisc_patches/tokreuse.py`, `AISC_TOK_REUSE=1`).** Byte-level BPE never merges across pre-token boundaries; right after a newline followed by a non-space (optionally after one space) there is always one in the Qwen pre-tokenizer. A sibling prompt is tokenized as `ids(old)[:k] + tokenize(new[c:])` with c ≤ common prefix − 256 at such a boundary where the old encoding has a token start. Offline (`scratchpad/tok/prefix_tok.py`): 0 mismatches on all 50 sample siblings and 1500 random cuts; 254 ms → 14 ms per sibling. In-server (book 32, 15 sibling pairs alternated): **TTFT 0.901 → 0.733 s, e2e 1.368 → 1.172 s**, identical outputs; reuse path 6–7 ms vs 262 ms.

**cand6** = cand5 + `AISC_ATTN_BF16` + `AISC_DCE` (L31 margin 4096) + `AISC_TOK_REUSE` (image ARG `AISC_FAST_DEFAULT=1`). Tokenization reuse checked on all 103 books of the full dataset (515 siblings): 0 mismatches, never a missing cut.

**cand6 validation (3090, 0 errors everywhere; peak server memory 22.8–23.4 GiB):**

| run | norm QPS | acc | TTFT mean/max | worst TTFT/solo (size-aware) | worst TPOT/solo |
|---|---|---|---|---|---|
| S2 k=1.5 cand5 (back to back) | 0.0706 | 0.8524 | 326 / 533 s | 13.3× (8.9×) | 5.9× |
| S2 k=1.5 **cand6** | **0.0717** | 0.8495 | **292 / 485 s** | 12.1× (**8.3×**) | 6.0× |
| S1 k=3 cand5 | 0.1082 | 0.8512 | 52 / 205 s | 5.1× (5.3×) | 5.8× |
| S1 k=3 **cand6** | **0.1083** | 0.8543 | 52 / 205 s | 5.1× (5.2×) | 5.9× |
| S4 k=3 cand5 | 0.1082 | 0.8465 | 216 / 1057 s | 26.4× (13.6×) | 3.8× |
| S4 k=3 **cand6** | 0.1082 | 0.8498 | 213 / 1053 s | 26.3× (13.5×) | 3.8× |

Overload (S2): +1.6 % QPS, −10 % mean TTFT. Keeping up (S1): the last request's tail is now short enough to round to **0.1083** (the tie-break digit, see above). S4 (interleaved 1053 s backlog) is unchanged — dominated by queueing, not compute. Accuracy differences are run-to-run noise (±0.003, both directions).

**Does the MTP head need its own attention?** (`scratchpad/mtp_attn.sh`, single requests, acceptance of the 1-token drafts)

| config | book 48 sum | book 32 sum | book 32 next / blank |
|---|---|---|---|
| base | 0.726 | 0.696 | 1.00 / 1.00 |
| MTP attention output zeroed everywhere | **0.384** | **0.415** | 0.83 / 0.33 |
| dce1 + dce2 (cand6) | 0.714 | 0.682 | 1.00 / 1.00 |

→ The MTP head depends heavily on its attention (acceptance nearly halves without it; summary decode 20 → 31 s). Skipping the MTP prefill pass entirely is **rejected**. A windowed MTP attention (recent W tokens only, which would let the MTP layer skip far book tokens) is the only remaining variant; upper bound ≈ 1 of 33 layers of prefill (~3 %), not queued for now.

**cand6 remaining scenarios** (vs the cand4 image runs of 12-05; not back to back, ±1 % clock drift):

| run | norm QPS | acc | TTFT mean/max | worst TTFT/solo (size-aware) | worst TPOT/solo | server peak |
|---|---|---|---|---|---|---|
| S5 long books (≤227k) cand4 | 0.0867 | 0.8435 | 435 / 694 s | 17.4× (6.9×) | 6.3× | |
| S5 **cand6** | 0.0863 | 0.8456 | 431 / 684 s | 17.1× (7.1×) | 6.3× | 23.36 GiB |
| S6 burst 12 cand4 | 0.1082 | 0.8514 | 71 / 321 s | 8.0× (4.9×) | 5.8× | |
| S6 **cand6** | 0.1082 | 0.8535 | 74 / 328 s | 8.2× (5.3×) | 5.9× | 23.36 GiB |
| S7 short books, 2× rate cand4 | 0.2156 | 0.8743 | 32 / 102 s | 2.6× (2.6×) | 4.0× | |
| S7 **cand6** | **0.2165** | 0.8646 | **28 / 88 s** | **2.2×** | **3.7×** | 23.09 GiB |

0 errors, no HTTP 400 at 227k, no OOM with the 192 MiB attention scratch. cand6 passes all seven scenarios.

**cand6 soak (repeat):** S1 0 err, **0.1083** again (TTFT 4.6×, TPOT 5.6×, acc 0.854); S4 0 err, 0.1082 (TTFT max 1013 s, TPOT 3.7×). Server peak 23.30 / 23.09 GiB. The 0.1083 on S1 is reproducible (2/2).

**Submitted v0.6.0 = cand6** (image sha256:3c7a4acb…, push digest sha256:6ed6f608…) on 2026-12-07 11:45 KST, after the user's approval ("S1 S4 통과하면 v0.6.0 제출하자").
