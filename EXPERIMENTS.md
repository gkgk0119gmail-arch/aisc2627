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

### 2026-12-07 (later) — INT8 attention in the server: built, measured, dropped

`aisc_patches/attn_i8.py` (`AISC_ATTN_I8=1`, experimental, never shipped): for prefill chunks ending ≥ 4096 tokens before the prompt end, Q/K/P/V are quantized to int8 on the fly per segment (K centred per kv head, per-token scales; P per row × 128-key block with the lost mass re-added × block-mean V; V per block × channel), Triton kernel with int8 `tl.dot`, exact LSE merge of 32768-token segments. Organizers have not answered whether activation INT8 is allowed (Q&A #20135718, still 0 replies on 12-07).

- Microbench (random data, 2176 queries, ctx 132k, 3090 at 1800 MHz): FlashInfer FP8 98.4 ms; QK8+PV16 85.9 ms (1.15×); **QK8+PV8 68.2 ms (1.44×)**. Larger tiles exceed the shared-memory limit.
- **In the server on real tensors** (book 48, `AISC_I8_VERIFY=1`, 9 attention calls per chunk): rel. diff vs the stock kernel 0.4–1.0 % (worst head 0.9–1.7 %), as predicted offline. Cumulative time to ctx 91k: quantize 5.6 s + attention 11.4 s + merge 0.2 s = 17.2 s vs stock FP8 14.7 s … per call at 91k: 102 ms vs 116 ms (**1.14–1.17×**). The exact BF16 path of cand6 already gives 1.05–1.19×. The transient quantization (LUT + divide + round over 2 × L × 4 × 256 values per chunk and layer) eats the kernel's gain.
- Side effect: MTP acceptance 0.714 → 0.654 (hidden states perturbed by ~1 %), summary text diverges.
- A100 outlook: worse, not better. The INT8 path trades tensor-core work for ALU work (scales, rounding, exp); the A100 has ~4.4× the 3090's tensor rate but fewer CUDA cores, so the ALU part weighs more there (SageAttention: 1.97× on a 3090 but 1.37× on an A100 for a hand-tuned kernel).

→ **Dropped.** No gain over the exact path locally, an accuracy cost, lower draft acceptance, unverifiable on the A100 and of unclear rule status. The module stays in the tree as a documented dead end (off unless `AISC_ATTN_I8=1`).

**Where does the time go under overload? (analysis in progress)** S2 (k = 1.5, cand6): 1255 s for 1.197 M cold prompt tokens and 10.1 k output tokens. Summaries decode at 43–138 ms/token (sum of summary decode wall time 829 s). A solo-rate estimate of the cold prefill gives only ~780 s, so ~35 % of the run is not explained by prefill compute at the solo rate (thermal throttling, decode-only steps, sibling suffixes, cache reloads?). `AISC_SCHED_PROF=1` (`lab.py`) now classifies every engine step (prefill-only / mixed / decode-only with or without pending prefill / between steps); runs `prof_c6_S2_s1p5`, `prof_c6_S1_s3`.

### 2026-12-07 (evening) — overload time accounting, two literature surveys, local GPU lost

**Scheduler time accounting** (`AISC_SCHED_PROF=1`, runs `prof_c6_S2_s1p5` / `prof_c6_S1_s3`; step counts are reliable, the per-category seconds of this first version were shifted by one step under async scheduling — fixed afterwards with a FIFO):

| run | prefill-only steps | mixed steps (chunk + decodes) | decode-only, prefill work pending | decode-only, nothing pending |
|---|---|---|---|---|
| S2 k=1.5 (1149 s) | 371 (787k tok, 2122/step) | 428 (449k tok, **1049/step**) | **2950** | 310 |
| S1 k=3 (first 673 s) | 280 | 94 | 543 | 1087 |

- In mixed steps the cold chunk is 1088 tokens, not 2176: the decode tokens take a slot of the 2176 budget and the remainder is trimmed to the Mamba block size. Costs ~2 % (extra cadence steps) and happens to protect TPOT; left alone.
- With the cadence (prefill every 2nd step) the decode-only-with-pending count should equal the mixed count (428). The other **~2500 decode-only steps (≈ 150–190 s of 1149 s, 13–16 %)** are steps where cold books wait but none is admitted. The 10-s engine log shows the pattern: e.g. 03:38:36–03:39:06 one request decoding at 26–29 tok/s, 16 waiting, KV usage flat at 64.7 %, then a drop to 7 % and the next book starts. Cause: a cold book is admitted only if its *whole* prompt fits into the free KV blocks (`scheduler_reserve_full_isl`); the pool holds ~290k tokens, so while a 150–200k book is still referenced by a decoding request the next book waits and the GPU runs bandwidth-bound decode-only steps at a few % of its compute capacity.
- This is **KV-memory head-of-line blocking**, and it should weigh more on the A100: prefill is ~4× faster there, decode only ~1.7×, so the summary-decode phases that block admission are a larger share of the cycle.
- Idea (not yet built): *soft admission* — let the next cold book start prefilling into the free blocks while the current book decodes (decode tokens ride along in the chunk steps), pause it (never preempt) when free blocks minus a reserve for the running decoders' remaining output run out, at most one such book at a time. Exact (no numeric change), rule-safe (admission control).

**Literature survey 1 — prefill compute** (`papers/survey2-prefill-compute.md`). Only one credible new direction: *late-layer cache fill* for book tokens (POP, arXiv 2602.03295; RidgeFill, arXiv 2611.09709 — verified by a second read of the HTML): book tokens run layers 0..S−1; for layers ≥ S the K/V (attention layers) and the recurrent state update (GDN layers) are computed from the layer-S state, attention read-out and MLP are skipped; the last 4096 tokens and all generated tokens run every layer. RidgeFill tests **Qwen3.5-9B** (identity fill, novel-token ΔNLL vs exact, 8K–128K documents): S=20 +0.006, S=16 +0.015, S=12 +0.023 nats; but filled-region needle retrieval at S=12 drops 99.8 → 80 %, and there are **no retrieval or ROUGE numbers for S ≥ 16**. This generalizes our DCE level 2 (which is the S = 31 attention-only case). Estimated gain at 100k context: S=22 ≈ 18–22 % of prefill (2 attention kernels + 10 MLPs), S=16 ≈ 33 %. Outputs change → accuracy rule decides; rule status of approximate prefill is unanswered by the organizers (same open Q&A item as INT8). Quality emulation written (`lab.latefill`, `AISC_LATEFILL=S`, mode words `lf<S>`; evaluation client `scratchpad/lf_eval.py`): not run yet.
Everything else surveyed was rejected: query-aware token selection (six questions share one cache), methods needing training, parallel block encoding (cannot merge GDN state), decode-only sparse attention, low-rank logits.

**Literature survey 2 — SLO scheduling** (`papers/survey2-slo-scheduling.md`). No total-work win in the literature. For the worst TTFT ratio, EDF with deadline = arrival + 10 × solo (with a feasibility look-ahead, shortest-first as overload fallback) dominates our wait/size (HRRN) order in theory; a slack ledger for decode-only steps is worth ~1–2 % in backlog. Their hypothesis that sibling suffixes halve the cold chunk is confirmed in the table above (it is the decode tokens that do it).

**Local GPU lost.** During `prof_c6_S1_s3` (673 s in, a decode-only step) the engine died with `CUDA error: unspecified launch failure`; the kernel log shows **Xid 79 "GPU has fallen off the bus"** at 13:01:40 KST followed by Xid 154 (reboot required). `nvidia-smi` no longer sees the card. This is a hardware-level event on the local 3090 (it had been throttling down to 225 MHz), not a fault of the image; the 31 errors of that run are connection errors after the crash. All GPU experiments are blocked until the machine is rebooted.

### 2026-12-07 (night) — late-layer fill: quality emulation, real implementation, speed

After the reboot (power limit now 280 W; desktop apps hold 1.5 GiB of GPU memory, so the lab server runs with a 4 GiB KV pool and the full-size bench does not fit). Lab scripts now live in `scripts/lab/` (`lab_server.sh`, `lf_eval.py`, `lf_report.py`, `mode_ab.py`); the scratchpad copies were lost in the reboot.

**Emulation** (`lab.latefill`, mode word `lf<S>`: layers ≥ S run but their output is discarded for book rows ≥ 4096 tokens before the prompt end). Score = official ROUGE-Lsum vs gold; "ref" = the BF16-KV reference run; base = cand6 behaviour (`bf16 dce1 dce2`).

| book (tokens) | mode | summary (ref) | 3 × next | 2 × blank | summary draft acceptance |
|---|---|---|---|---|---|
| 32 (74k) | base | 0.409 (0.413) | = ref | = ref | 0.709 |
| 32 | lf20 | 0.432 | identical text to base | identical | 0.646 |
| 48 (105k) | base | 0.315 (0.427), hit 1200 tokens | 1.0 ×3 | 1.0 ×2 | 0.891 |
| 48 | lf20 / lf16 / lf12 | 0.324 / 0.411 / 0.381 | 1.0 ×3 each | 1.0 ×2 each | 0.688 / 0.760 / 0.730 |
| 5 (144k) | base | 0.340 (0.355) | 1.0 ×3 | 1.0 ×2 | |
| 5 | lf20 / lf16 / lf12 | 0.404 / **0.094** / 0.314 | 1.0 ×3 each | 1.0 ×2 each | |

- Verbatim retrieval (next sentence, blank) survives every split tested, even S = 12, on 74k–144k books: 45/45 answers correct, 40/45 character-identical to base.
- Summaries are the risk: book 5 at S = 16 fell into a repetition loop (the model switched to the memorized original character names, "Elizabeth … Jane (Elizabeth? No, the text names …" until max_tokens) → 0.094 = 27 % of the reference, below the 60 % per-request floor. S = 20 and S = 12 were fine on that book. One such summary would invalidate a submission, so the failure *rate* matters, not the mean.

**Real implementation** (`aisc_patches/latefill.py`, `AISC_FILL=S`, mode word `fill<S>`; phase 1 = skip the MLP of layers ≥ S for the fill rows and, via `dce.FILL`, the attention kernel of attention layers ≥ S; the GDN core and the q/k/v/o projections still run). Book 32 at S = 20: the five short answers are character-identical to the emulation, the summary differs in wording (0.448; rounding order of the fused add).

**Speed, clock-normalized** (`mode_ab.py`, book 48, 105k tokens, cold prefill, 2 rounds, order reversed in round 2):

| mode | Gcycles | vs cand6 |
|---|---|---|
| cand6 (bf16 + dce1 + dce2) | 60.8 (60.6 / 61.1) | 1.000 |
| + fill24 | 52.4 (52.4 / 52.4) | 0.861 |
| + fill20 | 47.3 (47.4 / 47.2) | **0.777** |
| + fill16 | 42.3 (42.3 / 42.4) | 0.696 |

→ −22 % prefill at S = 20 with phase 1 alone (cumulative vs cand5 at 105k: 0.871 × 0.777 ≈ 0.68). Running: all 10 sample books × {base, fill24, fill20} (`results/lf_all10.jsonl`) to see how often a summary degrades.

### 2026-12-07 (night, 2) — where the blocked time sits, and `AISC_SOFT_ADMIT` (built, not yet measured)

**Per-book timeline of the S2 run** (`prof_c6_S2_s1p5`, cand6, k = 1.5; times in seconds from the start, reconstructed from the generator's arrival offsets + TTFT / e2e). "summary first token" = end of the book's cold prefill; a book's KV stays referenced until its summary (600–950 tokens) has finished.

| book | tokens | arrives | summary first token | previous book's summary done | books still referenced when the previous prefill ended | waits for memory |
|---|---|---|---|---|---|---|
| 5 | 144k | 7 | 85 | – | – | – |
| 14 | 208k | 70 | 279 | 110 | 5 (144k) → 353k > 291k | 85 → 110 (25 s) |
| 32 | 74k | 109 | 363 | 315 | 14 (208k) → 282k + suffixes | 279 → 315 (36 s) |
| 39 | 76k | 183 | 421 | 451 | 32 → 150k | no (prefills alongside the decode) |
| 43 | 180k | 268 | 613 | 530 | 32 + 39 → 330k | 421 → 451 (30 s) |
| 48 | 105k | 461 | 719 | 643 | 43 → 285k + suffixes | 613 → 643 (30 s) |
| 86 | 118k | 541 | 817 | 846 | 48 → 223k | no |
| 114 | 100k | 585 | 925 | 884 | 48 + 86 → 322k | 817 → 846 (29 s) |
| 134 | 71k | 680 | 982 | 1018 | 114 → 171k | no |
| 147 | 121k | 736 | 1110 | 1017 | 114 + 134 → 292k | 982 → 1017 (35 s) |

→ six of ten books wait 25–36 s each for a summary to finish: **≈ 185 s of 1144 s (16 %)**, consistent with the ~2500 surplus decode-only steps. In those intervals the GPU runs single-stream decode steps (bandwidth-bound, ~60 ms each) while 70–260k tokens of the pool are free. (S1 at k = 3 is unaffected: the last request finishes 0.8 s after the last arrival, QPS is at the generator's ceiling.)

**`aisc_patches/softadmit.py` (`AISC_SOFT_ADMIT=1`, experimental).** When upstream's whole-prompt gate rejects the head of the queue, admit it anyway if nobody else is prefilling and ≥ 512 blocks are usable; hold it back for a step (`next_decode_eligible_step`) whenever its next chunk would leave less than `reserve + 256` blocks free, where reserve = what the other running requests still need for prompt + max_tokens (+ parked loads). One such request at a time; while it is unfinished, other admissions must fit next to the running requests' remaining needs. It is never preempted by construction; scheduling only, outputs unchanged. Review note: `get_num_blocks_to_allocate(apply_admission_cap=False)` *records Mamba checkpoints* as a side effect — helpers must call the `True` variant. Test plan: micro-scenario `scripts/lab/soft_test.py` (book 5 then 48 on the 4 GiB lab pool), then S2 A/B and S1 on the production config.

### 2026-12-07 (night, 3) — late-layer fill rejected; soft admission works in the micro-scenario

**Late fill, real implementation, sample books** (`results/lf_all10.jsonl`; stopped after 5 of 10 books because the verdict was clear). Score = official ROUGE-Lsum vs gold; base = cand6 on the same server.

| summary of book | cand6 | fill24 | fill20 |
|---|---|---|---|
| 32 | 0.444 | 0.385 | 0.448 |
| 134 | 0.434 | 0.439 | 0.440 |
| 39 | 0.413 | 0.391 | 0.365 |
| 114 | 0.422 | 0.381 | **0.132** (repetition loop "Dr. Dr. Dr. …" until max_tokens) |
| 48 | 0.377 | 0.349 | 0.311 |
| mean | 0.418 | 0.389 (0.93×) | 0.339 (0.81×) |

- All 25 next / blank answers are character-identical to cand6 in both modes: verbatim retrieval does not need the late layers of far-away tokens.
- Summaries do: S = 20 produced a degenerate summary on 1 of 5 books (31 % of cand6 → below the 60 % per-request floor), after S = 16 had done so in the emulation on book 5. S = 24 never collapsed but is lower on 4 of 5 books, and on book 114 it invents a title and narrator name ("Mrs. Mary E. Brown (Pseudonym: Mila)") where cand6 gives the in-text (renamed) "Kerry Julian" — the binding of the dataset's replaced names is exactly what the skipped late-layer K/V carry.
- **Verdict: rejected.** −14 % (S = 24) to −22 % (S = 20) prefill is not worth a per-request failure probability of this size (one request below 60 % invalidates a submission), independent of the unanswered rule question. `latefill.py` stays in the tree as an experiment only. RidgeFill's "+0.006 nats at S = 20" does not transfer to long-form generation with the 60 % floor.

**Soft admission, first live runs** (lab server: 4 GiB pool = 204 blocks, no cache-aware admission, no host offload; `scripts/lab/soft_test.py 5 48`: summary of book 5 (144k), at its first token the summary of book 48 (105k) + two siblings of 5 + one sibling of 48).

- First attempt never triggered: **a KV block is 1088 tokens here, not 64** (the hybrid model's unified block = the linear-attention state interval; FlashInfer's 64-token pages are a sub-unit). The production pool is only ~267 blocks; my headroom of 256 "blocks" was the whole pool. Constants are now in real blocks: headroom 16, minimum usable room 32, per-request slack 2.
- With that fixed: `soft: #1 admitted early (105032 prompt tokens; 74 blocks free, 22 reserved)`, held 310 steps while book 5's summary decoded, 0 errors, no preemption.

| lab micro-scenario | book 48 summary first token | siblings of book 5 TTFT | everything done |
|---|---|---|---|
| upstream gate (FCFS lab config) | 210.7 s | 257 s (stuck behind the blocked book, then book 5 was evicted and re-prefilled) | 421 s |
| soft admission | 189.2 s | 2.2 s | 227.5 s |

The lab baseline is worse than production would be (production puts cached siblings first), so the real measure is the S2 A/B on the production config (`sa_soft_S2_k1.5` vs `sa_base_S2_k1.5`, running).

**S2 A/B on the production config** (cand6 image + working-tree plugin, k = 1.5, back to back, soft run first; 280 W power limit):

| run | duration | norm. req/s | TTFT mean / max | TPOT mean / max | worst TTFT / solo (size-aware) | worst TPOT / solo | err | acc |
|---|---|---|---|---|---|---|---|---|
| `sa_base_S2_k1.5` (cand6) | 1199 s | 0.0751 | 273 / 428 s | 121 / 596 ms | 10.7× (9.6×) | 5.6× | 0 | 0.849 |
| `sa_soft_S2_k1.5` (+ soft admission) | 1168 s | 0.0770 | 255 / 397 s | 147 / 573 ms | 9.9× (8.8×) | 5.6× | 0 | 0.844 |

- 5 early admissions, 0 preemptions, no error path taken. The lead builds up book by book (summary first token earlier by 3, 7, 9, 9, 21, 26, 25, 28, 28, 31 s).
- **−2.6 % duration, worst TTFT ratio −8 %** — far less than the 16 % of blocked time, for a structural reason: the early start can only use `free − reserve − headroom` blocks (51, 21, 39, 45, 33 blocks = 20–45 % of the book), then it is held until the previous summary releases its book; and the first blocks of a prefill are the cheap ones (attention cost grows with position). Each event moves ~5 s of work into the blocked interval. The summaries that share steps with the early chunks decode slower (TPOT mean 121 → 147 ms; the worst ratio is unchanged).
- Upper bound with a tighter reserve is maybe 4 %. Queue (running): reversed-order repeat with headroom 8 (`sa2_*`), then S4 and S1 with soft admission (must be neutral there).

### 2026-12-08 (00:30–01:30) — soft admission: no gain; found a real error source (HTTP keep-alive race) → cand7

**Soft admission, reversed-order repeat** (headroom 8 blocks):

| pair | 1st run | 2nd run |
|---|---|---|
| A (12-07 23:00) | soft: 1168 s, TTFT max 397 s, TPOT mean 147 ms | base: 1199 s, 428 s, 121 ms |
| B (12-07 23:40) | base: 1168 s, TTFT max 396 s, TPOT mean 126 ms | soft (headroom 8): 1198 s, 423 s, 158 ms |

→ the 2.6 % of pair A was an **order effect** (the second run of a back-to-back pair is ~30 s slower: heat). Soft admission: 0 ± 1 % on throughput and TTFT, summary TPOT +25 %, worst TPOT ratio 5.7× → 6.1×. **Dropped** (7 early admissions, no error, no preemption — it works, it just does not pay: the early part of a prefill is small and cheap, and the decoders it shares steps with slow down by about what is gained). `softadmit.py` stays in the tree as an experiment. Method note: A/B on this machine must be ABBA or interleaved; a single ordered pair shows ±2.6 %.

**An error in the baseline arm.** `sa2_base_S2_k1.5` (= cand6 as submitted): `en_sum/48/0` failed after 3 ms with `ServerDisconnectedError: Server disconnected`; the server log shows nothing and the other 59 requests are fine. Reconstructed timeline: another response (`en_sum_next/39/0`) had finished **5.011 s** before this request was sent. uvicorn closes an idle keep-alive connection after `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` = 5 s; the official client (one `aiohttp` session, pooled connections, client-side keep-alive 15 s) reused that connection at the moment the server closed it.

- Reproduction (`scripts/lab/keepalive_race.py`, 16 sessions, tiny requests, next request sent 5.000 s ± 15 ms after the previous response): **44 / 640 failed** (38 `ServerDisconnectedError`, 6 `ClientOSError`), all at delays 4.993–5.000 s → a window of ~2 ms per released connection.
- With `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600`: **0 / 640** at 5 s, 0 / 192 at 15 s ± 30 ms (the client's own keep-alive limit: the client closes, no race).
- Exposure: one hit in roughly 2400 local requests so far (≈ 2 ms × the rate at which responses complete ≈ 2 × 10⁻⁴ per request). For the 60-request sample ≈ 1 % per evaluation, for a 600-request hidden run ≈ 10 % — and one failed request invalidates the submission. Every vLLM-default submission (v0.4.0–v0.6.0 included) carries this.
- **cand7 = cand6 + `export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600` in `entrypoint.sh`** (image built as cand6's layers + the new entrypoint; plugin files byte-identical to cand6). Validation running: race test on the image as shipped, then S1 and S2 (`c7_*`).

**How stable are the scores run to run? (71 past runs, sample books, all candidates)** Motivation: the 60 % floor is per request against *one* baseline run.

- next / blank answers: deterministic. 3478 samples, every request always gets the same score (the nine apparent exceptions are S5 / S7 runs where the same id is a different question).
- Summaries drift with the batch pattern (which rows share a step changes GEMM rounding → a near-tie flips → different text), but each (image, scenario) pair reproduces its own text exactly. Spread per book: min / median / max = 0.394 / 0.417 / 0.454 (114), 0.400 / 0.442 / 0.483 (134), 0.288 / 0.338 / 0.393 (43), 0.259 / 0.347 / 0.446 (5), **0.229 / 0.357 / 0.446 (48)**.
- **Book 48 is the fragile one**: in 22 of 64 runs the summary enters a self-correction loop about the original (memorized) character names ("… Edward? No, the text states …") and runs to max_tokens: 0.229–0.342 instead of 0.35–0.45. cand6 under S2 lands on the 0.229 variant every time (3 of 3 runs), under S1 on a clean 0.377. Against a clean baseline draw (0.38–0.45) the 0.229 variant is 51–60 % → at or below the floor. Rough odds for this book: P(our 0.229-type loop) ≈ 6 % × P(baseline clean) ≈ 65 % ≈ 3–4 % per evaluation, larger if the hidden set has more such books (book 62: 0.207 vs 0.348 in two runs).
- This is the model's own instability on that prompt, not something FP8 / MTP / our patches add (MTP verification is greedy-exact; the loop also appears in cand2–cand5). Nothing exact can remove it; a server-side repetition penalty would, but it changes the model's outputs — a question for the organizers, not something to ship unasked.

**cand7 validation** (image as the evaluation starts it, no arguments; 2026-12-08 00:50–01:50):

| check | result |
|---|---|
| keep-alive race, 640 requests at 5.000 s ± 15 ms idle | **0 failed** (cand6-equivalent default: 44 failed) |
| `c7_S1_k3` | 0 errors, 1663 s → norm. 0.1083, acc 0.8527, TTFT mean / max 43 / 178 s, worst TTFT 4.5×, worst TPOT 5.7×, peak 23.1 GiB |
| `c7_S2_k1.5` | 0 errors, 1172 s → norm. 0.0768, acc 0.8492, TTFT 255 / 401 s, worst TTFT 10.0× (size-aware 8.9×), worst TPOT 5.4×, peak 23.1 GiB |

Same performance as cand6 (as expected: only the HTTP keep-alive setting differs). Running overnight: `c7_all86_k3` — all 86 servable books of the dataset (516 requests, k = 3), host memory sampled every minute.

**Full-dataset soak of cand7** (`c7_all86_k3`, 2026-12-08 01:55–05:57; all 86 servable books in book order, 516 requests, k = 3, 4 h 02 min):

- **0 errors of 516**; server log: 519 × HTTP 200, no 4xx / 5xx, no traceback, no CUDA error, no preemption.
- Peak GPU 23.2 GiB (server), host memory of the container flat at 70.5 GiB from the first hour on (the 64 GiB offload store, no growth).
- Accuracy 0.842 (local reference), normalised rate 0.1068 (ceiling 0.1083).
- TTFT: 9 of 516 requests exceed 10 x the size-aware solo estimate (worst 12.5 x; books 55, 62, 64, 65, 67 — a run of consecutive long books, mean prompt of the whole soak is 136k tokens against ~105k in the sample). 38 exceed 8 x. Same code path as v0.6.0 (cand7 only changes the keep-alive setting), so nothing new, but it shows the size of the margin under a harder book mix than the sample: a long-book cluster at the sample's arrival rate is already at the edge on this GPU.
- **Submitted as v0.7.0** (2026-12-08 05:58 KST, digest `sha256:956260f5...c67d`).

## 2026-12-08: third research round (three agents) and what it queued

Reports: `papers/audit-prefill-path.md`, `papers/survey3-spec-decoding.md`, `papers/survey3-systems.md`.

- **Prefill path audit**: the main model path is tight. What is left that is exact: the MTP head's tail on a prefill chunk that needs no draft (its MLP, the post-attention norm and the final norm are computed and thrown away, ~1.0-1.6 % of prefill) and the LM head on non-final chunks (0.2-0.4 %). Implemented the first as `AISC_DCE_MTP_TAIL` (`mtptail.py`, lab word `dce3`); A/B pending.
- **Speculative decoding survey**: for summaries no model-free method lifts 1.7 tokens per step by more than ~10 %. The one route with a real upper bound is a longer draft (K = 2-3) made cheap: measured K = 2 gives 2.34 tokens per step but TPOT only -8 %, i.e. the second draft costs ~20 ms per step. Candidate cause: each extra draft runs the full 248k x 4096 LM head (2 GB of weights read per draft). A draft-only shortlist head (16-32k rows; verification keeps the full head, so outputs stay exact) would remove most of that. Step profile at K = 1 / 2 / 3 queued to confirm where the time goes before building it.
- **Systems survey**: no public write-up of a comparable single-GPU serving contest found. Points at the same first priority (draft depth). Also: `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint` exist in this vLLM version; with one KV block = 1088 tokens for this model, sibling requests currently recompute up to 1087 tokens of shared prefix past the last full block. Finer matching would shorten the sibling suffix and the tail of the last request (which sets the S1 rate). Earlier note "not applicable" was a guess; S1 run on cand7 with the two flags queued (`pmu64_S1_k3`).


## 2026-12-08 (morning): why the soak had TTFT violations, and deadline-ordered admission (`AISC_EDF`, experimental)

Timeline of the soak (book arrivals every 167 s at k = 3): from book 29 on a backlog builds (long books 196k, 226k, 216k, 248k ...), and the cluster 49-56 (144k, 157k, 192k, 200k, 234k, 90k, 204k) pushes it to ~1300 s. TTFT ratio by book size in that stretch: long books 4.5-6.5 x, short books (55, 62, 64, 65, 67: 69k-101k) 10.1-12.5 x. First-token order was 55, 57, 62, **54 (234k)**, 63, **56 (204k)**, 65, 64, 67: the urgency rule (waiting time / tokens, "most stretched first") picked the long books that had waited longest, and each of them costs a short book 3-5 x of its own solo time.

The limit is a deadline per request: arrival + 10 x solo(prompt length). Solo time grows faster than linearly (0.283 k + 0.00334 k^2 s), so a 234k book can wait 2490 s and a 69k book only 358 s. Earliest deadline first uses that; "most stretched so far" does not.

Book-level replay of the soak's arrivals (`sim_policy.py`, single server, service = 1.1 x solo + 40 s, which reproduces the measured maximum 12.6 x and the 5 books above 10 x):

| policy | max ratio | books > 10 x | mean ratio |
|---|---|---|---|
| arrival order | 17.9 | 9 | 4.1 |
| shipped (waiting / tokens, gate 3) | 12.6 | 5 | 3.7 |
| waiting / solo time | 11.8 | 1 | 3.3 |
| shortest first | 13.6 (a long book) | 1 | 2.5 |
| **earliest deadline, S = 10** | **9.2** | **0** | 3.0 |

Flat for a deadline scale S of 7-12 in this calibration and 10-20 in two others (below ~8 it turns into arrival order, above ~30 into shortest-first); gate 2 or 3 both fine, gate 4 loses it.

Implementation (`aisc_patches/edf.py`, `AISC_SJF=1 AISC_EDF=1`): same gate as before; cold books ordered by the deadline of their oldest waiting request, `arrival + S * scale * (k + 0.0118 k^2)` with S = 12 and `scale` (s per unit) measured on this server from completed cold prefills (median of the last 5; prior 0.2). The order now covers the first 96 waiting requests, not only the 16-request cache-aware window (a short book arrives far behind that window in a deep backlog); cached prefixes are still only looked up inside the window. Unit-tested against a fake scheduler (gate, deep backlog, cached-first, blocked request keeps its slot, idempotent, scale measurement).

Test scenario chosen with the replay so that the two rules separate in ~45 min: books 46-67 (15 books) at k = 2.2 -> predicted max 17 x (shipped) vs 7 x (deadline). Queued: `edf_seg_k2.2`, `base_seg_k2.2`, then `edf_S2_k1.5`, `edf_S1_k3` for regressions.

## 2026-12-08 (06:00-06:45): results of the queued experiments

**Finer prefix hits** (`pmu64_S1_k3`: cand7 image + `--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`, vs `c7_S1_k3`):

| | cand7 | + match unit 64 |
|---|---|---|
| errors / norm. rate | 0 / 0.1083 | 0 / 0.1083 |
| TTFT mean / max | 43 / 178 s | 41 / 173 s |
| TPOT mean / max | 56 / 413 ms | **40 / 184 ms** |
| worst TPOT ratio | 5.7 x | **2.5 x** |
| "next" answers: TPOT mean | 77 ms | 49 ms |
| sibling TTFT median (hits) | 0.645 s | 0.562 s |
| last request e2e | 0.864 s | 0.847 s |
| peak GPU | 23.1 GiB | 23.2 GiB |

All 50 next / blank answers identical; the 10 summaries differ as they always do when step composition changes (mean summary score 0.392 -> 0.401, 2 up > 0.02, 1 down). The gain is on the latency of whoever decodes while a sibling's suffix is prefilled (shorter suffix = shorter stall), i.e. TPOT margin, which can be traded for prefill share under overload. Config only, already in vLLM. Still to check before use: S2, the long-book segment, a soak.

**MTP draft length, step profile** (book 32 summary, lab server; profiler syncs, so absolute times are inflated):

| K | execute_model | MTP propose | acceptance per position | tokens / step |
|---|---|---|---|---|
| 1 | 60.0 ms | 4.6 ms | 0.737 | 1.74 |
| 2 | 62.5 ms | 10.1 ms | 0.712, 0.473 | 2.18 |
| 3 | 61.8 ms | 14.9 ms | 0.692, 0.442, 0.231 | 2.37 |

One extra draft costs ~5 ms of propose (MTP layer + LM head), not the ~14 ms per step inferred earlier from client-side TPOT; the profile does not show where the rest went (the profiler's syncs hide the async overlap). A shortlist head can save at most ~3-4 ms of those 5 per draft. Under overload decode-only steps are ~6 % of GPU time, so the whole topic is worth <= 2 % there; parked behind the admission and prefix work.

**MTP tail skip** (`AISC_DCE_MTP_TAIL`, book 48 cold prefill, ABBA, clock-normalised): 61.1 -> 60.2 Gcycles (**-1.5 %**), same output. Matches the audit's estimate. Candidate for the next image after a full-run output check.

## 2026-12-08 (07:00-09:00): deadline-ordered admission, measured

cand7 image + working-tree plugin, `AISC_EDF=1` vs shipped rule. TTFT ratio = TTFT / solo estimate of that prompt.

| scenario | rule | errors | max ratio | requests > 6 x | mean ratio | TTFT mean | duration |
|---|---|---|---|---|---|---|---|
| books 46-67, k = 2.2 (90 req) | shipped | 0 | 8.3 | 24 | 3.47 | 262 s | 2024 s |
| | **deadline** | 0 | **5.4** | **0** | **2.11** | 222 s | 2069 s |
| S2 (k = 1.5, 60 req) | shipped (`c7_S2_k1.5`) | 0 | 8.9 | 12 | 3.99 | 255 s | 1172 s |
| | **deadline** | 0 | **6.7** | **2** | **3.08** | 215 s | 1117 s |
| S1 (k = 3) | deadline | 0 | 4.2 | - | - | 39 s | 1663 s (gate never fires: 0 activations, as shipped) |

- Per book in the segment (shipped > deadline): 54 (234k) 1.4 > 5.0, 55 (90k) 7.3 > 2.7, 57 (102k) 4.8 > 1.2, 63 6.4 > 2.7, 64 7.3 > 2.5, 65 (69k) 6.9 > 3.8, 67 (75k) 8.3 > 3.6. The long book pays, as designed, and stays far inside its own limit.
- The measured scale settles at 0.21-0.35 s per unit (solo fit: 0.283), i.e. the self-calibration works; the first sample of a run is low (prefill without competing decodes).
- Duration: +2.2 % on the segment, -4.7 % on S2: the last book of the run differs (deadline order leaves a long one for the end). Opposite signs, same total output tokens (12.9k vs 13.4k, 9.9k vs 10.0k) -> treated as end-of-run composition, not a throughput change. TPOT unchanged (worst 7.7 x vs 7.8 x, 5.2 x vs 5.4 x).
- The replay predicted the direction and the winner but overestimated the shipped rule's worst case here (17 x predicted, 8.3 x measured): the real server prefills two short books concurrently, the replay is strictly serial.
- S1 note: 0.1082 vs 0.1083 is the 4th-decimal rounding on the last request's e2e (887 ms vs 864 ms; raw 0.108249 vs 0.108251), unrelated to the policy (inactive in S1).

**Degenerate summaries (accuracy-floor risk, not ours to fix exactly).** In the soak 6 of 86 summaries ran to max_tokens; two are hard repetition loops: book 56 (0.065, in all 3 runs so far: "... is incorrect; the text provided is a novel titled ..." repeated 53 times) and book 54 (0.099 in the soak, a clean 0.366 in both segment runs), plus book 48's self-correction loop (0.318). Greedy decoding of this model on these prompts; whether a given run loops depends on rounding. If the baseline's run of such a book happened to be clean, the looping variant is below 60 % of it. Question for the organizers rather than something to patch (a repetition penalty would change outputs).

## 2026-12-08 (09:00-09:50): finer prefix hits under S2, MTP tail skip over a full S1; cand8 built

| run | errors | duration | norm. rate | TTFT mean / max | max TTFT ratio | TPOT mean / max | worst TPOT ratio |
|---|---|---|---|---|---|---|---|
| `c7_S2_k1.5` (cand7) | 0 | 1172 s | 0.0768 | 255 / 401 s | 8.9 | 118 / 537 ms | 5.4 x |
| `pmu64_S2_k1.5` (cand7 + match unit 64) | 0 | **1085 s** | **0.0830** | **199 / 312 s** | **6.7** | **70 / 179 ms** | **2.5 x** |
| `pmu64_S1_k3` | 0 | 1663 s | 0.1083 | 41 / 173 s | 4.4 | 40 / 184 ms | 2.5 x |
| `pmutail_S1_k3` (+ MTP tail skip, working-tree plugin) | 0 | 1663 s | 0.1083 | 38 / 168 s | 4.2 | 40 / 184 ms | 2.5 x |

- The prefix hit rate barely moves (82.8 % -> 83.0 % of prompt tokens), so the gain is not saved prefill work: it is the *shape* of a sibling's prefill step. With a 1088-token unit every sibling arrival costs the running decodes a step of up to ~1100 + suffix tokens; with 64 it is a short step. Decodes finish sooner (TPOT -41 %), their KV blocks are released sooner, the next book is admitted sooner (TTFT mean -22 %, duration -7 %). One run per arm; the soft-admission A/Bs put the repeatability of S2 at about +-1 %.
- The admission gate still sees cold books with the 64-token unit (6 activations in both S2 runs).
- MTP tail skip over a whole S1: 0 errors, all next / blank answers identical to the run without it, 6 summaries differ (step timing), accuracy 0.8539 vs 0.8542.

**cand8** = cand7 + `AISC_EDF=1` + `AISC_DCE_MTP_TAIL=1` + `AISC_PMU=64` (`--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`), built from the working tree (`--build-arg AISC_C8_DEFAULT=1 --build-arg AISC_PMU_DEFAULT=64`, plus the cand6 args), image `aisc2627:cand8` (sha256:239f7c43...). Not submitted. Validation on the image as shipped is running: keep-alive race, `c8_S1_k3`, `c8_S2_k1.5`, `c8_seg_k2.2`, `c8_all86_k3`.

## 2026-12-08 (09:50-16:00): cand8 validation on the image as shipped (no arguments, no mounts)

Start: ready in 157 s, 23569 MiB after ready, all patches logged (`EDF=1 MTP_TAIL=1 PMU=64`). Keep-alive race test (5 s +- 15 ms idle gaps, 640 requests): 640 ok.

| scenario | image | errors | duration | norm. rate | TTFT mean / max | max TTFT ratio (> 6 x) | TPOT mean / max | worst TPOT ratio | server peak |
|---|---|---|---|---|---|---|---|---|---|
| S1 (k = 3) | cand7 | 0 | 1663 s | 0.1083 | 43 / 178 s | 4.6 | 56 / 413 ms | 5.7 x | 23095 MiB |
| | **cand8** | 0 | 1663 s | 0.1083 | 37 / 162 s | **4.1** | 37 / 169 ms | **2.3 x** | 23087 MiB |
| S2 (k = 1.5) | cand7 | 0 | 1172 s | 0.0768 | 255 / 401 s | 8.9 (12) | 118 / 537 ms | 5.4 x | 23109 MiB |
| | **cand8** | 0 | **1077 s** | **0.0835** | 190 / 382 s | **6.2** (1) | 73 / 237 ms | **2.6 x** | 23353 MiB |
| books 46-67 (k = 2.2, 90 req) | cand7 | 0 | 2024 s | 0.0978 | 262 / 650 s | 8.3 (24) | 92 / 564 ms | 7.8 x | 23347 MiB |
| | **cand8** | 0 | 2016 s | 0.0982 | 193 / 1180 s | **5.1** (0) | 75 / 289 ms | **3.1 x** | 23094 MiB |

- No non-200 response, no traceback, no `edf: disabled`, no `mtptail` fallback in any run. Gate activations: 0 (S1), 5 (S2), 8 (segment).
- The two parts add up as measured separately: S2 duration 1172 s (cand7) -> 1117 s (deadline order alone) / 1085 s (match unit alone) -> 1077 s (both). Duration over the sum of the ten books' solo prefill times (881 s): 1.33 -> 1.22, so what is left above pure cold prefill is ~20 % (decode-only steps, summaries decoding alongside, the tail).
- Segment, max TTFT ratio per book (cand7 > cand8): 55 8.3 > 3.2, 62 5.1 > 2.1, 63 6.4 > 2.0, 64 7.3 > 1.7, 65 8.0 > 3.4, 67 8.3 > 2.0; the long book 54 (234k) 1.4 > 4.7 (waits 1180 s, its own limit is ~2500 s).
- Outputs: all next / blank answers have the same score and length as cand7's in every run (50/50, 50/50, 75/75); summaries differ as usual (0/10, 1/10, 1/15 identical). Book 54's summary looped in the cand8 segment run (0.366 -> 0.097, 1200 tokens), as it did in the cand7 soak: the known run-to-run instability of that summary, not specific to this image (see the note on degenerate summaries).

**Full-dataset soak** (86 books, 516 requests, k = 3, ~4 h; `c8_all86_k3` vs `c7_all86_k3`):

| | cand7 | cand8 |
|---|---|---|
| errors / non-200 | 0 / 0 | 0 / 0 |
| duration, norm. rate | 14494 s, 0.1068 | 14524 s, 0.1066 |
| TTFT mean / max | 234 / 1297 s | **147** / 1664 s |
| TTFT ratio: max, > 10 x, > 8 x, > 6 x, mean | 12.5, **9**, 38, 70, 2.39 | **6.5, 0, 0, 7**, 1.19 |
| TPOT mean / max | 65 / 810 ms | **41 / 316 ms** |
| worst TPOT ratio (out > 8 tokens) | 4.8 x | 3.5 x |
| worst TPOT, outputs of <= 8 tokens | 810 ms | 316 ms |
| accuracy (mean; summaries only) | 0.8420; 0.346 | 0.8410; 0.354 |
| summaries at max_tokens / below 0.15 | 6 / books 54, 56 | 6 / book 56 |
| server GPU peak | 23215 MiB | 23380 MiB |
| host memory (container) | flat | flat at 70.5 GiB from the first hour on |

- 20 gate activations, no fallback message, no traceback. The requests that were above 10 x with cand7 (books 55, 64, 65: 69-101k tokens behind a cluster of long books) are at <= 3.4 x; the worst now is book 62 (79k) at 6.5 x and the 248k book 40 at 6.0 x. The duration is the arrival span (ceiling), as before.
- **Next / blank answers are not bit-stable over a run this long**: 6 of 430 differ between the two soaks (4 change the score: `next/64/2` 1.0 -> 0.08, `next/67/2` 1.0 -> 0.07, `next/136/0` 0.11 -> 1.0, `blank/141/1` 1.0 -> 0.75; a different option letter or quote). Wrong vs gold: 23 (cand7) and 24 (cand8) of 430, so neither image is "more wrong". In the 10-book sample (9 runs, 4 configurations) and in the 15-book segment (3 runs) the same comparison gives 0 differences, so the fragile questions are ~1 % of the full set and none is in the sample. (Runs of different scenarios cannot be compared this way: the question instances are rebuilt per scenario.)
  Consequence for the 60 % per-request floor: any server that is not bit-identical to the baseline flips a near-tie multiple-choice answer now and then, and a flipped answer scores ~0.1 against a baseline 1.0. Same class as the looping summaries: a property of greedy decoding on near-ties, not of a particular change. Belongs in the question to the organizers (how the baseline's own run-to-run variation is treated).

**Verdict**: cand8 passes everything cand7 passed, removes the TTFT violations of the soak, and halves the TPOT exposure. Ready to submit as v0.8.0 on approval (next slot: 2026-12-09).

## 2026-12-08 (15:35-16:50): can the new TPOT margin buy prefill share? (no decode-only steps on cand8)

cand8 image + `--prefill-schedule-interval 1` (every engine step may carry a prefill chunk), then cand8 unchanged again.

| run | errors | duration | TTFT mean / max | max TTFT ratio | TPOT mean / max | worst TPOT ratio | worst TPOT, <= 8 tokens |
|---|---|---|---|---|---|---|---|
| `c8_S2_k1.5` (10:30) | 0 | 1077 s | 190 / 382 s | 6.2 | 73 / 237 ms | 2.6 x | 237 ms |
| `c8psi1_S2_k1.5` (15:40) | 0 | 1087 s | 199 / 395 s | 6.4 | 115 / 398 ms | 4.6 x | 398 ms |
| `c8b_S2_k1.5` (16:30, cand8 repeat) | 0 | 1139 s | 221 / 431 s | 6.7 | 88 / 294 ms | 2.5 x | 294 ms |
| `c8_S1_k3` | 0 | 1663 s | 37 / 162 s | 4.1 | 37 / 169 ms | 2.3 x | 145 ms |
| `c8psi1_S1_k3` | 0 | 1663 s | 41 / 172 s | 4.4 | 52 / 332 ms | 4.6 x | 309 ms |

- **Rejected.** Dropping the decode-only steps sits between the two cand8 runs on duration (1087 s vs 1077 / 1139 s), i.e. at most ~2 % and inside the spread, and it costs most of the TPOT margin just gained (2.5 x -> 4.6 x, short answers 237 -> 398 ms). Interval 2 stays.
- **The same image repeats S2 within 5.8 %** here (1077 s in the morning, 1139 s after six more hours of load), wider than the +-1 % seen between back-to-back runs. So the S2 duration gain of cand8 over cand7 (1172 s, one run at 05:00) is somewhere between 3 % and 8 %; the latency ratios are the robust part (TPOT 2.5-2.6 x vs 5.4 x, TTFT 6.2-6.7 vs 8.9 in both cand8 runs).
- All next / blank answers identical across the three S2 runs and the S1 runs.

## 2026-12-08 (16:55-19:25): cand8 over the rest of the scenario matrix

Image as shipped. Reference rows: cand6 (`v6_c6_*`, = cand7 for these) and, for the shuffled order, cand4 (`c4img_S1shuffle_s3`, the only earlier run of that scenario).

| scenario | image | errors | norm. rate | duration | TTFT mean / max | max TTFT ratio (> 10 x) | TPOT mean / max | worst TPOT ratio |
|---|---|---|---|---|---|---|---|---|
| S4 interleaved | cand6 | 0 | 0.1082 | 1663 s | 213 / 1053 s | 13.5 (3) | 70 / 277 ms | 3.8 x |
| | **cand8** | 0 | 0.1082 | 1663 s | 141 / 1043 s | **5.8** (0) | 42 / 182 ms | 3.2 x |
| shuffled order | cand4 | 0 | 0.1082 | 1664 s | 297 / 869 s | 20.0 (8) | 126 / 826 ms | 4.5 x |
| | **cand8** | 0 | 0.1082 | 1663 s | 192 / 1033 s | **5.2** (0) | 74 / 268 ms | 3.7 x |
| S5 long books | cand6 | 0 | 0.0863 | 2086 s | 431 / 684 s | 7.1 (0) | 91 / 456 ms | 6.3 x |
| | **cand8** | 0 | **0.0941** | **1913 s** | 290 / 951 s | **4.7** (0) | 53 / 210 ms | 2.9 x |
| S6 burst of 12 | cand6 | 0 | 0.1082 | 1663 s | 74 / 328 s | 5.3 (0) | 65 / 431 ms | 5.9 x |
| | **cand8** | 0 | 0.1083 | 1663 s | 61 / 298 s | 4.2 (0) | 43 / 199 ms | 2.6 x |
| S7 short books, 2 x rate | cand6 | 0 | 0.2165 | 1247 s | 28 / 88 s | 2.3 (0) | 81 / 294 ms | 3.7 x |
| | **cand8** | 0 | 0.2182 | 1237 s | 25 / 83 s | 2.3 (0) | 53 / 197 ms | 2.7 x |

- No non-200, no traceback, no fallback in any of the five. Server peak 23.09-23.36 GiB as before. Gate activations 3 / 5 / 7 / 0 / 0.
- S4 was the one scenario where the shipped rule still left requests above 10 x (13.5 x); deadline order brings it to 5.8 x. S5 (ten books of 212-262k) is 8 % shorter; the cand6 runs are from the day before (before the reboot and the power limit), so read the duration as "not worse".
- Next / blank answers vs the reference image, same scenario: S4 0 of 50 differ; shuffled 1 (`blank/14/1` 0.6 -> 0.75); S5 1 (`next/128/0` 0.07 -> 1.0); S6 1 (`blank/14/1` 1.0 -> 0.6: "the Lady Golda" instead of "Gallivespians", which every S1 / S2 run answers); S7 2 (`next/18/0`, `next/18/1` 0.21, 0.11 -> 1.0). Both directions, 4 of the 5 in cand8's favour. `blank/14/1` is a sample question, so the fragile ~1 % is not entirely outside the sample: it differs only in the two scenarios where a sibling can arrive before the book's prefix is cached (burst, shuffled order), which suggests (not verified) that the answer depends on whether the request prefilled the book itself or resumed from a cached prefix.

## 2026-12-08 (19:30) - 12-09: sustained overload over the whole dataset (k = 2.2), cand8 then cand7

`c8_all86_k2.2` (86 books, 516 requests, arrivals 1.36 x denser than the k = 3 soak, 3.2 h):

- **6 errors**: all six requests of book 40 (248k tokens, the longest) hit the client's 3600 s total timeout without a first token. No non-200, no traceback, no fallback; 6 gate activations (the backlog never drains, so the gate stays on).
- 131 of the 510 answered requests are above 10 x size-aware TTFT (max 14.6 x, mean 5.9; TTFT mean / max 695 / 3064 s). Norm. rate 0.0965, TPOT 77 / 338 ms (worst 4.0 x), accuracy 0.840, server peak 23.4 GiB, host memory flat.
- Reading: this load is past what the server can carry (the queue grows for the whole run), and deadline order under an infeasible load serves every book right at its deadline: the answered requests pile up at ~14 x (= S x measured scale / solo fit = 12 x 0.33 / 0.283), and the book with the furthest deadline (12 x 0.33 x 974 units = 3860 s for 248k tokens) crosses the client timeout. A timeout always comes after a TTFT violation (10 x the solo time of the longest book is ~2800 s here), so there is no load at which errors appear while the SLO still holds; but errors and SLO misses may not be judged alike, so the long tail should be capped below the client timeout if cand7 does not show the same failure.
- The measured scale drifts up under load (0.18 -> 0.33 s per unit), which stretches every deadline by the same factor.

`c7_all86_k2.2` (same load, cand7, run right after):

| | cand7 | cand8 |
|---|---|---|
| errors (client timeout 3600 s) | 6 (book 54, 234k) | 6 (book 40, 248k) |
| requests above 10 x size-aware TTFT | 314 of 510 | **131** of 510 |
| max / mean TTFT ratio | 44.7 / 15.5 | **14.6 / 5.9** |
| by prompt size: mean ratio (requests > 10 x) | < 100k: 23.7 (135); 100-180k: 13.4 (143); > 180k: 7.0 (36) | 4.7 (24); 6.1 (67); 7.4 (40) |
| TTFT mean / max (answered) | 1223 / 2786 s | **695** / 3064 s |
| duration, norm. rate | 12438 s, 0.0902 | **11629 s, 0.0965** |
| TPOT mean / max, worst ratio | 98 / 1289 ms, 5.1 x | 77 / 338 ms, 4.0 x |

- The shipped rule loses one long book to the timeout as well, and breaks the limit for three times as many requests: at this load neither image holds the SLO, and cand8 is the better of the two on every row except the single longest wait. So the overload run is not a reason to hold cand8 back. -> **cand8 submitted as v0.8.0 (2026-12-09)**.
- Still worth doing next: a cap on the deadline so that the longest book's first token leaves before the client timeout (it would have saved the 6 errors here: book 40 was held for its 3860 s deadline while books that arrived half an hour later were served), and a better rule for infeasible load than "everyone at its deadline".
- Duration: cand8 6.5 % shorter over 516 requests (cand8 ran first; the order effect seen so far is ~2.6 %), in line with the 3-8 % of the S2 runs.

## 2026-12-09 (02:20-03:20): overload step accounting on cand8; backfilling has no premise

`AISC_SCHED_PROF=1` on cand8 (working-tree plugin mounted; the profiler's "does the head fit" test was in 64-token units, now in real 1088-token blocks, plus a new class `dec_blocked_fit` = decode-only step, head does not fit, but some other waiting cold book would fit right now). Step counts are reliable; the per-class seconds are still smeared across neighbouring steps under async scheduling (a 1088-token mixed step cannot take 0.12 s), so times below are steps x ~60 ms for decode-only steps.

| run | prefill-only steps (tokens) | mixed steps (tokens, decode req-steps) | decode-only, head blocked by KV | ... and another book would fit | decode-only, cadence / other pending | decode-only, nothing waiting |
|---|---|---|---|---|---|---|
| `prof_c8_S2_k1.5` (1085 s) | 362 (756k) | 456 (463k, 578) | 2496 | **38** | 455 | 64 |
| `prof_c8_seg_k2.2` (2059 s) | 735 (1534k) | 707 (720k, 1006) | 4691 | **3** | 376 | 0 |

- Decode-only steps: 3053 in S2 (~180 s, 17 % of the run), 5070 in the segment (~300 s, 15 %). Almost all of them are "blocked" steps: one or two summaries decode, the pool (267 blocks) is held by their books, the head of the queue does not fit.
- **Backfilling (admit a later book that fits while the head is blocked) is dead on arrival**: in 1.5 % / 0.06 % of the blocked steps is there a cold book that would fit. Deadline order has already served the short books; what waits behind a blocked head is at least as large.
- What the blocked steps really are: of ~5300 decode request-steps in S2, 89 % run in decode-only steps and only 11 % ride on a prefill step. A decode-only step costs its ~60 ms floor (the weights are read once per step) whatever the pool does, so the 17 % is the price of the *number of engine steps decoding needs*, not of memory as such. It shrinks only with more tokens per step (longer MTP draft), more decodes per step (1705 of the 3053 steps carry a single request), or a cheaper step. Soft admission (12-07) and "no decode-only steps" (12-08) both failed for this reason: they move decode steps around, they do not remove any.
- Hence the next measurement: MTP draft length 2 and 3 on cand8 under S2 (`k2_S2_*`, `k3_S2_*`, interleaved with K = 1), which was parked on a "<= 2 %" estimate that used a wrong share of decode-only time (6 % instead of 15-17 %). With the profiled 2.18 / 2.37 tokens per step against 1.74 the step count drops 20 / 27 %, i.e. up to 3-4 % of the run here, and more on the A100 where prefill is ~4 x faster and decode only ~1.7 x.

## 2026-12-09 (03:25-06:10): MTP draft length 2 and 3 on cand8 (S2 overload, S1)

cand8 image + `AISC_SCHED_PROF=1`, draft length overridden through `VLLM_EXTRA_ARGS` (the log shows 2 / 3 per-position acceptance rates, so the override is live). Run order: K2, K3, K1, K3, K2 (S2, k = 1.5), then K2, K3 (S1, k = 3). The three earlier cand8 S2 runs are K = 1 too.

| S2 (k = 1.5) | duration (s) | norm. rate | TTFT mean / max (s) | TPOT mean / max (ms), worst ratio | decode-only steps | peak (MiB) |
|---|---|---|---|---|---|---|
| K = 1: `c8_S2`, `c8b_S2`, `prof_c8_S2`, `k1_S2_a` | 1077, 1139, 1099, **1142** (mean 1114) | 0.0835-0.0788 | 190-238 / 382-454 | 73-88 / 193-329, 2.5-2.7 x | 3053, 3566 (two profiled runs) | 23096-23353 |
| K = 2: `k2_S2_a`, `k2_S2_b` | 1084, 1075 (mean 1080) | 0.0830, 0.0837 | 199 / 392, 199 / 386 | 81 / 257, 82 / 360, 2.2-2.3 x | 2646, 2750 | 23231, 23282 |
| K = 3: `k3_S2_a`, `k3_S2_b` | 1082, 1102 (mean 1092) | 0.0832, 0.0817 | 203 / 395, 215 / 414 | 66 / 180, 67 / 235, 2.2 x | 2293, 2096 | 23276, 23284 |

| S1 (k = 3) | duration | TTFT mean / max, ratio | TPOT mean / max, worst ratio | peak |
|---|---|---|---|---|
| K = 1 `c8_S1_k3` | 1663 | 37 / 162 s, 4.1 x | 37 / 169 ms, 2.3 x | 23087 |
| K = 2 `k2_S1` | 1663 | 38 / 165 s, 4.1 x | 37 / 172 ms, 2.4 x | 23287 |
| K = 3 `k3_S1` | 1663 | 36 / 158 s, 4.0 x | 27 / 117 ms, 1.5 x | 23276 |

- 0 errors, no non-200 in all seven runs. Per-position acceptance: K = 2 0.70 / 0.41; K = 3 0.62 / 0.38 / 0.17 (last log window; mean accepted length 2.1-2.2 against 1.73 at K = 1).
- The step count falls as predicted (decode-only steps -12 to -24 % at K = 2, -28 to -38 % at K = 3, depending on which of the two profiled K = 1 runs is the reference), **the run time does not follow clearly**: K > 1 runs are 1075-1102 s, K = 1 runs 1077-1142 s. Means differ by 2-3 %, the K = 1 spread alone is 6 %, and the rank test over the eight runs gives p ~ 0.17. Within this session the single K = 1 run is 4-5 % slower than its neighbours, but it is one run. Read: "not slower, perhaps 2-3 % faster under overload"; not a result yet.
- TPOT: worst per-request ratio 2.2-2.3 x against 2.5-2.7 x under S2; at S1 K = 3 gives 1.5 x against 2.3 x (one run each). TPOT is not the binding limit (TTFT is), so this is margin, not rate.
- Answers: all 50 next/blank answers of the K = 2 / K = 3 runs are identical to the three earlier cand8 runs. The same-session K = 1 run differs from all of them in `en_sum_blank/14/1` (the known near-tie question) - so that flip is not tied to the draft length. Summaries differ run to run as always (gold-score mean 0.38-0.40, minimum 0.33-0.35 at K > 1 against 0.23 in three of the four K = 1 runs: the looping summary of that book did not loop here; no claim that this is systematic).
- Memory: peak 23231-23287 MiB against 23096-23353 MiB at K = 1: no visible cost.
- Decision: draft length 3 is a candidate for cand9 only together with something that moves the rate; alone it does not justify a submission. Needs an interleaved repeat (K = 1 vs K = 3, >= 3 pairs) before it counts as a throughput gain.

## 2026-12-09 (06:11-09:30): deadline cap under sustained overload (`c8cap_all86_k2.2`)

cand8 image + working-tree plugin, `AISC_EDF_CAP=2700` (deadline = min(arrival + 12 x scale x units, arrival + 2700 - scale x units)), 86 books at k = 2.2, against `c8_all86_k2.2` (no cap).

| | cand8 (no cap) | cap 2700 |
|---|---|---|
| errors | **6** (book 40, client timeout) | **0** |
| requests > 10 x TTFT (size-aware), max | 131, 14.6 x | **208**, 23.9 x |
| by prompt size: mean ratio (> 10 x) | < 100k: 4.7 (24); 100-180k: 6.1 (67); > 180k: 7.4 (40) | 8.3 (76); 7.2 (90); 7.3 (42) |
| TTFT mean / max | 695 / 3064 s | 791 / 2775 s |
| duration, norm. rate | 11629 s, 0.0965 | 11585 s, 0.0980 |
| TPOT mean / max, worst ratio | 77 / 338 ms, 4.0 x | 75 / 357 ms, 4.0 x |
| peak GPU | 23380 MiB | 23297 MiB |

- The cap does what it is for: no request reaches the client timeout (longest first-token wait 2775 s, book 54, 234k; the target was 2700 s, so the overshoot is ~75 s). No non-200, no plugin error, 8 gate activations.
- Its price at this load: the long books it pulls forward push short books back, 131 -> 208 requests over 10 x and the worst ratio moves from 14.6 x to 23.9 x (now on 76-86k books). At an infeasible load this is a trade of hard errors against more limit violations, not a fix; no order is.
- When does it change anything: the cap shortens a deadline if 13 x scale x units > cap, i.e. for the largest book (974 units) and cap 3000 at a scale above 0.237 s/unit (the S1 runs reach 0.22-0.27, the overload run 0.33-0.37). A shortened deadline only changes the *order* against books whose own deadline lies between the capped and the uncapped value, which for that book (at scale 0.27, assuming units proportional to the solo-time fit) means a 70k book that arrived ~40 minutes later or a 200k book that arrived ~9 minutes later; in the runs that keep up (S1, S2: longest wait under 7 minutes) no such pair waits together. With 2700 the cap reaches down to ~175k-token books at scale 0.35; with 3000 only above ~190k.
- Decision: ship the cap as insurance against timeouts with a value that displaces fewer books, **3000** (first token of the longest book by ~3075 s, leaving ~500 s for the answer). To be confirmed in the k = 2.2 soak of the next candidate image; not a reason for a submission by itself.

## 2026-12-09 (09:30-11:00): why a cached sibling takes 0.2 s for one book and 0.85 s for another

The last request of a run is a sibling of an already computed book (a blank question), and its latency is the tail that sets the 4th decimal of the rate when the system keeps up (sample: 60 / (554.0 + tail)). On cand8 it is 0.84 s locally (cand7: 0.86 s): the finer match unit did not shorten it, although the median blank went from 0.78 to 0.52 s. Per book, with nothing else running (`c8_S1_k3`; same pattern in `k3_S1`):

| book (tokens) | 5 (144k) | 39 (76k) | 114 (100k) | 43 (180k) | 134 (71k) | 48 (105k) | 147 (120k) |
|---|---|---|---|---|---|---|---|
| blank TTFT (s) | 0.20-0.27 | 0.22 | 0.25 | 0.34 | 0.35-0.38 | 0.50 | **0.84-0.85** |

- Not tokenization: the reuse path takes 4-9 ms for every sibling of every sample book (offline replay of the patch on all 60 prompts).
- Step trace (`AISC_SIB_TRACE=1`, new in `lab.py`; `sibtrace2_S1_k3`; the first attempt `sibtrace_S1_k3` logged nothing because it read a field that does not exist): where each sibling resumes.
  - Books 5, 32, 39, 43, 114: at the last 64-token boundary of the **summary's** prompt (e.g. 144384 for book 5), then 2 small steps (+64, +40-50 tokens, ~65 ms each) and the first token.
  - Books 14, 48, 134, 147 (and 86, where it costs nothing): at the last full 1088-token block; the sibling recomputes P mod 1088 tokens (147: 941, 48: 557, 134: 304; P = end of the shared text), e.g. the last request: +1024 tokens (0.71 s), +26, then decode. Every sibling of the book, every time.
  - The split is exactly "does the summary's question (27 tokens after the book) cross a 64-token boundary": P mod 64 >= 37 for 14, 48, 134, 147; < 37 for the others.
- Mechanism (vLLM source): a request registers one sub-block resume point, the last hash boundary of its own prompt, for the attention groups (`FullAttentionManager._cache_partial_tail_block`: "intermediate hash boundaries inside the same cache block are intentionally skipped") and for the recurrent state. The shared-prefix junction logic of `--enable-mamba-shared-prefix-checkpoint` (first sibling stops at the junction and caches the state there) needs the attention groups to match further than the recurrent-state group; they cannot, they know only that one boundary. `shared_prefix_boundary` is 0 for all 50 siblings of the run: the option we ship does nothing on this workload; what helps half of the books is the tail checkpoint.
- Fix under test (`aisc_patches/finehits.py`, `AISC_FINE_HITS=1`): also register the interior 64-token boundaries of the last 1088 tokens of the prompt for the attention groups (lookup keys onto existing blocks; attention KV is append-only, so the block holds exactly the KV of each such prefix). Then the first sibling sees "attention matches to floor64(P), state only to the block floor" = a junction, stops there and caches the state (upstream path), and the later siblings resume at floor64(P). Junctions that would save < 128 tokens are suppressed (a stop costs a ~60 ms step).
- Functional test (`fine_mini`: cand8 image + working-tree plugin, books 48, 114, 147, k = 3, tracer on; this scenario builds its own question instances):
  - book 48: first sibling resumes at 104448, junction detected at 104960 (= floor64(P)), the four later siblings resume at 104960; blanks 0.25 / 0.22 s (0.50 s before);
  - book 147: junction at 120576, later siblings resume there; blanks 0.26 / 0.30 s (0.85 s before);
  - book 114 (already fast): unchanged, resumes at 99968, no junction;
  - 16 interior boundaries registered per request tail, 7 junctions below 128 tokens suppressed, 0 errors, all 15 next / blank answers score 1.00 against gold.
- **cand9** = cand8 + `AISC_FINE_HITS=1` + `AISC_EDF_CAP=3000` (image `aisc2627:cand9`, sha256:42f6c3ec..., built with `--build-arg AISC_C9_DEFAULT=1 --build-arg AISC_EDF_CAP_DEFAULT=3000` on top of the cand8 arguments). MTP draft length stays 1. Not submitted. Validation on the image as shipped is running: start + keep-alive race, `c9_S1_k3`, `c9_S2_k1.5`, then `c9_all86_k3`, `c9_seg_k2.2`, the scenario matrix and `c9_all86_k2.2`.

## 2026-12-09 (11:30-12:35): cand9 validation, part A (image as shipped)

Start: ready in 162 s, 23440 MiB after ready, all patches logged (`EDF=1/cap3000 ... PMU=64 FINE_HITS=1`). Keep-alive race (5 s +- 15 ms, 640 requests): 640 ok.

| | cand8 | cand9 |
|---|---|---|
| S1 (k = 3): errors, norm. rate | 0, 0.1083 | 0, 0.1083 |
| S1 TTFT mean / max, worst ratio | 37 / 162 s, 4.1 x | 38 / 167 s, 4.3 x |
| S1 TPOT mean / max, worst ratio | 37 / 169 ms, 2.3 x | 37 / 163 ms, 2.2 x |
| S1 **last request e2e** (`en_sum_blank/147/1`) | 0.844 s | **0.279 s** |
| S1 blank answers on a cached book, e2e median / mean (16) | 0.395 / 0.466 s | 0.280 / 0.373 s |
| S1 peak GPU | 23087 MiB | 23096 MiB |
| S2 (k = 1.5): errors, duration, norm. rate | 0; 1077-1142 s (4 runs); 0.0788-0.0835 | 0; 1092 s; 0.0824 |
| S2 TTFT mean / max, worst ratio (size-aware) | 190-238 / 382-454 s, 6.2-7.0 x | 200 / 393 s, 6.5 x |
| S2 TPOT mean / max, worst ratio | 73-88 / 193-329 ms, 2.5-2.7 x | 67 / 225 ms, 3.1 x |
| S2 peak GPU | 23096-23353 MiB | 23111 MiB |

- All 50 next / blank answers identical to cand8 in S1 and in S2 (same scenario each). Summaries differ run to run as always (gold-score mean 0.41 / 0.40, minimum 0.35 / 0.34).
- Per book in S1, blank TTFT cand8 -> cand9: 147: 0.85 -> 0.28; 134: 0.36 -> 0.21; 48 (second blank): 0.51 -> 0.26; books that were fast stay where they were (5: 0.20-0.27, 39: 0.19-0.22, 114: 0.24-0.25). Book 86's blanks arrive while its summary decodes (0.5-0.7 s in both images).
- With the sample's formula 60 / (554.0 + tail), 0.844 s rounds to 0.1081 and 0.279 s to 0.1082 (0.1083 needs < 0.27 s); on the faster evaluation GPU both tails are shorter. How much this can show depends on the size of the evaluation run: one 4th-decimal step is ~0.5 s of tail for a sample-sized run, ~5 s for a run ten times as long.
- The log counter "junction #100" in these runs counts lookups, not requests: a sibling that waits behind its book's prefill is looked up at every scheduling pass and reports the upstream "attention blocks ahead of recurrent state" junction each time (as it did before the patch; it is admitted only after the book is computed).
- What is left in a sibling's 0.28 s: ~50 ms before the engine sees it, a first step to the sibling's own tail boundary (+128 tokens, 110-160 ms), a second prefill step (+12-37 tokens, 80-100 ms), then decode steps of ~50 ms. Dropping the stop at the sibling's own tail boundary would save one step (~80 ms); not done (it changes the scheduler's chunk split for a ~10 % chance of one more rounding step).

## 2026-12-09 (11:47-16:30): cand9 validation, part B (full-dataset soak, long-book segment)

| | cand8 | cand9 |
|---|---|---|
| all 86 books, k = 3 (516 req): errors / non-200 | 0 / 0 | 0 / 0 |
| duration, official rate | 14524 s, 0.0355 | 14508 s, 0.0356 |
| TTFT mean / max, worst size-aware ratio, > 10 x | 147 / 1664 s, 6.5 x, 0 | 152 / 1107 s, 7.3 x, 0 (4 requests > 6 x) |
| TPOT mean / max, worst ratio | 41 / 316 ms, 3.5 x | 44 / 240 ms, 3.3 x |
| peak GPU (server), container host memory | 23094 MiB, 70.6 GiB flat | 23267 MiB, 70.6 GiB flat |
| long-book segment peak GPU (server) | 23380 MiB | 23105 MiB |
| long-book segment, k = 2.2 (90 req): errors, duration | 0, 2016 s | 0, 2045 s |
| segment TTFT mean / max, worst size-aware ratio | 193 / 1180 s, 5.1 x | 210 / 1207 s, 5.1 x |
| segment TPOT mean / max, worst ratio | 75 / 289 ms, 3.1 x | 63 / 211 ms, 3.5 x |

- No "fine_hits: disabled", no junction filter error, no traceback in either run; deadline gate activated 20 / 8 times.
- Next / blank answers vs cand8 in the same scenario: segment 75 / 75 identical; soak 428 / 430. The two that differ are both in book 67 (`en_sum_next/67/2`, `en_sum_blank/67/0`) and that pair has flipped between runs of one image before (c7_all86_k2.2 and c8cap_all86_k2.2 give cand9's answers, c7_all86_k3 / c8_all86_k3 / c8_all86_k2.2 the other ones). This time cand9 has the two that match the gold answers (next 0.914 -> 0.918, blank 0.975 -> 0.976).
- Summaries: book 54 came out as the repeating-question loop (1200 tokens, gold score 0.09) in both cand9 runs. Not new: the same output is in c7_all86_k3 and c8_seg_k2.2 (c8_all86_k3 got the normal 0.36 one). Across all 1596 summaries recorded so far the books with a loop variant are 48 (0.23-0.32 vs 0.36), 54 (0.09 vs 0.36), 56 (always 0.07), 63 (once), 79 (0.19-0.26). This is the open accuracy question (the 60 % per-request floor is measured against the organizers' output, which we do not have for these books), unchanged by cand9.
- The junction lines in these logs with "resume 0" are lookups of requests waiting behind their book's prefill (attention blocks of the running sibling already match, recurrent state does not yet); upstream behaviour, they are admitted after the book is computed. Cache-hit rates at request 298: local 77.4 % / host 21.1 % (cand8 75.6 % / 25.9 %).

## 2026-12-09 (16:35-22:35): cand9 validation, part C (scenario matrix, sustained overload)

| scenario (k = 3) | cand8 | cand9 |
|---|---|---|
| S4 interleave: errors, norm. rate, TTFT max, worst size-aware ratio | 0, 0.1082, 1043 s, 5.8 x | 0, 0.1083, 1027 s, 5.6 x |
| S4 TPOT worst ratio; last request e2e | 3.2 x; 0.928 s | 3.0 x; 0.376 s |
| shuffled order: errors, TTFT max, worst ratio, TPOT worst | 0, 1033 s, 5.2 x, 3.7 x | 0, 995 s, 4.9 x, 3.3 x |
| S5 long books: errors, duration, TTFT mean / max, worst ratio | 0, 1913 s, 290 / 951 s, 4.7 x | 0, 1816 s, 262 / 701 s, 4.4 x |
| S6 burst 12: errors, TTFT max, worst ratio; last request e2e | 0, 298 s, 4.2 x; 0.838 s | 0, 293 s, 4.1 x; 0.284 s |
| S7 15 short books at 2 x rate: errors, norm. rate, worst TTFT / TPOT ratio | 0, 0.2182, 2.3 x / 2.7 x | 0, 0.2196, 2.0 x / 2.5 x |
| peak GPU (server) over the five | 23091-23362 MiB | 22990-23108 MiB |

- Next / blank answers vs cand8, same scenario: 50/50, 49/50, 50/50, 49/50, 75/75. The two differences are both `en_sum_blank/14/1` (the known near-tie question). No plugin error line in any run.
- S5 is the one scenario where the deadline cap is visible at k = 3 (four books over 200k): 5 % shorter run, TTFT max 951 -> 701 s.

**Sustained overload, 86 books at k = 2.2** (`c9_all86_k2.2`; cap 3000 as shipped):

| | cand8 (no cap) | cand8 + cap 2700 | cand9 (cap 3000) |
|---|---|---|---|
| errors | 6 | 0 | **0** |
| duration, official rate | 11629 s, 0.0439 | 11585 s, 0.0445 | 12272 s, 0.0420 |
| TTFT mean / max | 695 / 3064 s | 791 / 2775 s | 1090 / 3403 s |
| longest request end to end | 3601 s (timeout) | 2802 s | 3450 s |
| requests > 10 x (size-aware), max | 131, 14.6 x | 208, 23.9 x | 247, 28.3 x |
| TPOT mean / max, worst ratio | 77 / 338 ms, 4.0 x | 75 / 357 ms, 4.0 x | 79 / 311 ms, 4.1 x |
| peak GPU (server), container host memory | 23396 MiB | 23297 MiB | 23378 MiB, 70.8 GiB |
| GPU clock mean (1 / min samples) | 857 MHz | not logged | 833 MHz |

- No timeout, no non-200, no plugin error; 429 / 430 next / blank answers identical to the cap-2700 run (the other one is `en_sum_blank/69/1`).
- The margin is thinner than planned: the longest first-token wait is 3403 s (planned ~3075 s), the longest request ends 150 s before the client's 3600 s limit. With 2700 the overshoot was 75 s, here 403 s.
- This run was also 5.9 % longer than the cap-2700 run (12272 vs 11585 s). The logged GPU clock was 2.8 % lower than in the uncapped cand8 run; the rest is unexplained. The measured prefill speed samples of the deadline patch are the same in the three runs (median 0.27-0.29 s/unit). In the other back-to-back comparisons cand9 is not slower (S2 1092 s inside cand8's 1077-1142 s, segment +1.4 %, S5 -5 %, S7 -0.6 %), so there is no consistent sign; one run cannot separate order effects from machine drift.
- At this load both capped runs break the 10 x limit for 200+ requests, so no cap value makes the regime valid; the cap only decides whether the failures are limit violations or client timeouts. Kept at 3000 for this image; 2700 leaves more room and is the value to prefer if the cap is touched again.

**Verdict**: cand9 passed everything cand8 passed (10 runs on the image as shipped, 0 errors, no plugin failure, memory in cand8's range, answers identical except questions that flip between runs of one image), with the last-request tail at 0.28-0.38 s instead of 0.84-0.93 s.

**Submitted v0.9.0 = cand9** (image sha256:42f6c3ec…, push digest sha256:ceea4ac7…) on 2026-12-10 00:02 KST, on the user's instruction of 12-09 evening ("review, and if there are no errors submit after midnight"; push the repository with it).

## 2026-12-09 22:40 - 12-10 01:27: after cand9, part D (one-step sibling, load sweep, MTP draft length)

All on the cand9 image; `sib1_*` mount the development package with `AISC_SIB_ONESTEP=1` (scratchpad `dev/sibstep.py`, not in the repository), `c9k3_*` add `--speculative-config {"method":"mtp","num_speculative_tokens":3}`.

**One-step sibling** (drop the tail-checkpoint stop when a cached sibling's remaining chunk would reach the prompt end, so its prefill takes one engine step instead of two):

| run | result |
|---|---|
| `sib1_mini` (books 48, 114, 147, k = 3) | 0 errors, 15 / 15 next / blank answers identical to the cand9 mini run; stops dropped as intended (`+153 tokens in one step`); `en_sum_blank/147` end to end 274 / 291 ms vs 288 / 318 ms |
| `sib1_S1_k3` | 0 errors, 0.1083, last request 0.276 s (cand9 0.28 s), TTFT max 4.2 x, 50 / 50 next / blank answers identical |

- Expected 80-100 ms, measured 5-30 ms: with async scheduling the second step was already overlapping the first one's return. Of a cached sibling's ~280 ms, ~48 ms is the wait for the first schedule, ~130 ms the first step (attention over the 120k context for ~150 new tokens), the rest is outside GPU steps. Not adopted on this evidence; the sample's last request would need < 0.27 s to move the 4th decimal.
- Hashing the prompt for the prefix cache is not the hidden cost: 5.5 ms for 120k tokens (sha256, 1886 hashes at unit 64).

**Load sweep on the sample (cand9 as shipped)**:

| k | duration vs last arrival | normalized req/s | TTFT max (size-aware) | last request |
|---|---|---|---|---|
| 3.0 | 1662 / 1662 s | 0.1083 | 4.3 x | 0.28 s |
| 2.5 | 1385 / 1385 s | 0.1083 | 5.2 x | 0.284 s |
| 2.0 | 1116 / 1108 s | 0.1075 | 5.8 x | 0.653 s |
| 1.5 (S2) | 1085-1092 / 831 s | 0.0826-0.0830 | 6.5-6.6 x | 218-223 s |

- The local card keeps up down to k = 2.5 and is at the edge at k = 2.0 (the run ends 8 s after the last arrival). If the evaluation card is >= 2.5 x the local one the score is the 0.1083 ceiling; around 2 x the third decimal depends on throughput.

**MTP draft length 3 vs 1 at S2 (k = 1.5), cand9**:

| run | duration | TTFT max | summary tokens out | next / blank answers vs K = 1 |
|---|---|---|---|---|
| `c9k1_S2_c`, `c9k1_S2_d` (K = 1) | 1089, 1085 s | 392, 388 s | 9174, 9222 | (base) |
| `c9k3_S2_c`, `c9k3_S2_d` (K = 3) | 1044, 1069 s | **941, 966 s** | 8643, 8808 | 50 / 50 identical |

- K = 3 ends 2-4 % earlier, but in both K = 3 runs `en_sum_blank/14/1` (208571 tokens, the last sibling of the 208k book) is served last of all 60 requests: its five book-mates finish within 2 s of the summary's first token (as with K = 1), it does not, and it completes 0.8 s after the last other request of the run (so it is not a cold re-prefill at the end; it is held back for as long as anything else is running). The K = 3 runs on cand8 (`k3_S1`, `k3_S2_a`, `k3_S2_b`) do not show this, so it is an interaction of the interior prefix-match boundaries (cand9) with K = 3; with K = 1 (as shipped) it does not occur in any validation run. Traced in part F below.
- Summaries differ between K = 1 and K = 3 (different verification batches -> near-tie flips, then divergence): mean summary score 0.398 / 0.399 vs 0.390 / 0.396, minimum 0.338 vs 0.323 / 0.339.

## 2026-12-10 01:28 - 01:55: part E (where a cached sibling's 0.26 s goes) and part F (the K = 3 straggler)

**Part E** - cand9 image + development package with wall-clock stamps in both processes (`AISC_TAIL_TRACE`, scratchpad `dev/pkg/aisc_patches/tailtrace.py`), requests sent one at a time (summary, then the five siblings, twice), books 147 and 48; `results/tailprof_{base,onestep}/timeline.txt`. `en_sum_blank/147/1`, first pass (the same request that ends the sample), ms after the client sends:

| stage | at | cost |
|---|---|---|
| HTTP body received and parsed, handler starts | +9 | 9 |
| prompt rendered (tokenized with prefix reuse) | +26 | 17 |
| input processing, hand-over to the engine process | +38 | 12 |
| engine: request pre-processing (block hashes etc.) | +52 | 13 |
| engine: first step scheduled | +54 | 2 |
| engine: prefill of the 154 new tokens in two steps (128 to the tail checkpoint, 26 to the end), first token | +198 | 144 |
| API server: `OutputProcessor.process_outputs` for the first token | +256 | **57** |
| client sees the first token / end | +257 / +258 | 1 |

- The 57 ms is the streaming detokenizer. vLLM builds each request's `tokenizers.decoders.DecodeStream` with all prompt ids ("native prefill"); on its first step the stream decodes the whole prefill twice (prefix, then prefix + token) and only then drops it. 51-60 ms for every request of these 105-120k-token books (first pass and repeat alike), < 1 ms for later tokens; proportional to prompt length (~100 ms at 208k).
- The repeat pass (identical prompt, resume at the tail checkpoint, 26 new tokens) takes 155-185 ms end to end: 52 ms before the engine starts, ~56 ms of engine steps, ~60 ms detokenizer.
- One-step variant: first token leaves the engine at +186 instead of +199 (same conclusion as part D).

**AISC_DETOK_SUFFIX** (written, scratchpad `dev/pkg/aisc_patches/detokprime.py`): prime the stream with the shortest suffix of >= 16 prompt tokens that decodes without a replacement character (up to 64; otherwise upstream priming). With a byte-level decoder the emitted text only depends on the prefill through decode(prefill + new) minus decode(prefill), and a suffix that is valid UTF-8 on its own leaves both that difference and the stream state after the first emission unchanged. Offline check in the image (tokenizers 0.23.3, the model's tokenizer; 400 prompts cut at random points of a 120k-token mix incl. Korean / Chinese / emoji / chat-template tokens, 60 real output tokens or 40 random ids each, both `skip_special_tokens` values): 800 cases, 0 different step outputs, 2 without a clean suffix; first step 15.3 ms -> 0.04 ms on average. Live measurement: part G.

**Part F** - `k3_stuck` (cand9 + K = 3, books 5, 14, 32, 39 at k = 1.5, `AISC_STUCK_TRACE`): reproduced, `en_sum_blank/14/1` 343 s vs 188-204 s for its book-mates. Sequence:

1. When the 208k summary reaches its first token, its five siblings are admitted in one wave. With K = 3 each admitted sibling takes 13 free KV blocks (free: 46 -> 33 -> 20 -> 7) and the fifth allocation fails (128 new tokens, 7 blocks free). With K = 1 all five fit.
2. The request is not retried while the wave drains; the next cold book is admitted and evicts book 14 from the GPU cache.
3. From then on its only hit is the host copy (208384 tokens = 192 blocks to load back at once). That load is admitted only when it fits in the free blocks beside the running requests' reservations - in practice when nothing else is running (free 183 with one request running: refused; admitted at 0 running). Then 187 tokens are computed and it answers.

- So the interior-boundary patch is not what blocks the request. Why the cand8 K = 3 runs escaped is not traced (guess: there the siblings resume at the block floor and are not all admitted in the same step). The trigger is K = 3's per-request block reservation in a full pool, and the long wait is upstream's rule for whole-book loads from the host cache. The same sequence is possible with K = 1 whenever a sibling's allocation fails in the wave, but it did not happen in any cand9 validation run (86 books at k = 3 and k = 2.2 included).
- K = 3 therefore costs cache capacity exactly where it is short (big books), and its gain is 2-4 % of duration in the overloaded scenario only. Not pursued unless the leaderboard shows the evaluation is throughput-bound.
- (The first guess, `_reserve_prefill_lookahead`, is not involved: prefill lookahead is 1 for this drafter at K = 3.)

## 2026-12-10 01:50 - 02:36: part G (short detokenizer prefill live), faster prefix reuse, cand10 built

**`tailprof_detok`** (cand9 image + development package, `AISC_DETOK_SUFFIX=1`, same one-at-a-time client as part E), `en_sum_blank/147/1`, first pass:

| | cand9 | + AISC_DETOK_SUFFIX |
|---|---|---|
| first token leaves the engine | +199 ms | +197 ms |
| `process_outputs` for it | 57 ms | < 1 ms |
| client sees the first token | +257 ms | **+198 ms** |
| request ends | +258 ms | +255 ms |

- Time to first token drops by the full 57-60 ms on every request (repeat pass: 143-202 ms -> 94-118 ms). The end of this request barely moves on the local card: its 4 answer tokens need two more decode steps (+224, +253), which used to hide behind the detokenizer. On a faster GPU those steps shrink and the 57 ms would have been exposed.
- 5 of the 10 summaries of `dtk_S1_k3` are byte-identical to `c9_S1_k3` (670-1028 tokens each; the others diverge mid-text as between any two runs), all 50 next / blank answers identical.

**Prefix-reusing tokenization, cheaper** (`tokreuse.py`): the common prefix of the new prompt and the book's reference is found by comparing 64k-character chunks and bisecting only the chunk that differs (3.3 ms -> ~0.2 ms); a reused prompt no longer replaces the book's reference entry, so no offset list is built for it and its id list is copied once (2.4 ms -> ~0.6 ms). Offline in the image: the 60 sample prompts in four arrival orders, twice, plus five edited variants = 485 calls, 0 differences from full tokenization; reuse median 1.9-2.4 ms. In the server: 13.5-16 ms -> 3.0 ms (144k), 25.7 -> 6.0 ms (208k).

**`dtk_S1_k3`** (cand9 image + both changes from the development package): 0 errors, 0.1083, TTFT max 4.0 x, last request **0.253 s** (cand9 0.28 s, one-step variant 0.276 s), server peak 23086 MiB.

- Robustness, found in review after the first build: with a fixed reference, a prompt that diverges early from it would have its long tail re-tokenized on every request. Now, if more than 64k characters would be tokenized after the cut, the prompt is tokenized in full and becomes the reference (the old behaviour for that case). Offline test extended: early divergence 205 ms once, then 3-5 ms, 0 differences.

**cand10 built** (local only, rebuilt 02:35 with the fallback): `aisc2627:cand10` = sha256:30119df9150b..., cand9 + `AISC_DETOK_SUFFIX=1` + the cheaper prefix reuse + deadline cap 2700 s instead of 3000 (the value part C said to prefer). Package and entrypoint in the image are byte-identical to the working tree (13 files). Validation (`val_c10.sh`: start check, keep-alive race, S1, S2, S4, shuffle, S5, S6, S7, segment, 86-book soak, sustained overload) started 02:36.

## 2026-12-10 03:00: late siblings (re-reading the 86-book runs after part F)

Part F's sequence is not K = 3 only. A sibling that cannot start from the GPU cache (its book's recurrent-state checkpoint was evicted, or it arrives after the book left the GPU) is an ordinary "cold" request for the queue order although the host copy makes it a ~0.3 s job (192 blocks loaded in 0.2 s in part F). It then waits behind the cold books ahead of it, and a whole-book load is admitted only when the blocks fit beside the running prefill's reservation.

Siblings whose first token comes > 60 s after their own summary's first token ("late"):

| run | late siblings | examples |
|---|---|---|
| `c9_all86_k3` | 12 of 430 | book 40 (248k): all five, 1080-1107 s (summary 476 s) = 4.0 x; book 139 (247k): one, 670 s; books 32, 55, 62 (74-90k): 207-317 s = 4.7-7.3 x |
| `c8_all86_k3` | 21 | book 40: 1637-1664 s = 6.0 x; books 32, 55, 62, 65 |
| `c9_seg_k2.2` | 2 of 75 | |
| `c9_all86_k2.2` | 32 of 430 (14 of them > 10 x) | (total > 10 x: 40 summaries + 207 siblings) |

- In the keeping-up 86-book run the two worst first-token ratios of the whole run (7.3 x, 7.0 x) are late siblings; without them the maximum is 6.3 x (a summary). Under sustained overload they are a small part of the violations (14 of 247): there the queue itself is the problem.
- Possible remedy (not built): order requests whose book was prefilled recently but is no longer on the GPU right after the locally cached ones ("host-warm first"), so the host load is tried as soon as blocks are free. Worth ~1 x of margin at k = 3 on the full dataset; needs a GPU test on the segment and the soak. Deferred until the leaderboard shows which regime matters.

## 2026-12-10 02:36 - 06:35: cand10 validation, scenario matrix (image as built, sha256:30119df9...)

Start check: ready in 156 s, 23424 MiB after ready, all patches reported enabled in both processes (`DETOK_SUFFIX=1`, `EDF=1/cap2700`); keep-alive race 0 / 640.

| scenario | cand10 | cand9 | next / blank answers vs cand9 |
|---|---|---|---|
| S1, k = 3 | 0 err, 0.1083, TTFT max 3.7 x, TPOT 1.9 x, last request **0.259 s** | 0.1083, 4.3 x, 2.2 x, 0.28 s | 50 / 50 |
| S2, k = 1.5 | 0 err, 1018 s (0.0884), TTFT max 6.2 x, TPOT 3.5 x | 1085-1092 s (0.0824-0.0830), 6.5 x, 3.1 x | 50 / 50 |
| S4 interleave, k = 3 | 0 err, 0.1083, 5.1 x, last 0.352 s | 5.6 x, 0.376 s | 50 / 50 |
| shuffle, k = 3 | 0 err, 0.1083, 4.6 x | 4.9 x | 50 / 50 |
| S5 big books first, k = 3 | 0 err, 1708 s (0.1054), TTFT max 469 s = 3.1 x | 1816 s (0.0991), 701 s = 4.4 x | 50 / 50 |
| S6 burst 12, k = 3 | 0 err, 0.1083, 3.2 x, last 0.259 s | 4.1 x, 0.284 s | 50 / 50 |
| S7 rate 0.2, 15 short books | 0 err, 0.2220, 2.0 x, TPOT 2.3 x | 0.2196, 2.0 x, 2.5 x | 74 / 75 (`en_sum_blank/106/1`) |
| segment (15 long books), k = 2.2 | 0 err, 1924 s (0.1029), TTFT max 578 s, 6.7 x (11 requests > 6 x) | 2045 s (0.0968), 1207 s, 5.1 x | 75 / 75 |

- No non-200, no `disabled after` / `Traceback` / `no clean suffix` in any server log; server peak 23091-23320 MiB (cand9 22990-23360).
- `en_sum_blank/106/1` is a three-way near tie that already differed between scenarios of one image: "Charles" in every 86-book run (cand7-9), "the Milans" in every earlier S7 run, "Milans" (score 1.0) here. Different token count (5 vs 6), so it is the model's choice under different batch timing, not a detokenizer effect.
- **The 6 % shorter overloaded runs are not the patches.** The deadline patch's first prefill-speed sample is the same cold 144k-token prefill in every sample run: 0.199-0.213 s/unit in all cand8 / cand9 runs (0.228 once, `c9_S6_k3` at 18:09), 0.192 (`dtk_S1_k3`, 02:01) and 0.187 (`c10_S1_k3`, 02:43) after the card had been nearly idle for 10-40 min, 0.194 at 03:14, back to 0.205 at 05:09 (`c10_S6_k3`) after hours of load. The likeliest reading is that the card is 5-9 % faster when it starts cool (not verified with a clock log); durations of overloaded runs are comparable only at the same thermal state. Method change: log temperature and clock for every run, not only the soaks.
- Segment: a different order, not a regression. In the cand9 run the 234k book was overtaken until 1207 s; here it was served in arrival order after 271 s (the gate switched on 4 times instead of 8, so probably fewer than three cold books were waiting at that moment) and three mid-size books waited longer instead (376-578 s, 6.2-6.7 x). At k = 2.2 this scenario sits on the gate's edge; both outcomes are inside the limit. The cap is not the decider (the big book's deadline is 2435 vs 2735 s after arrival, far beyond either wait).

## 2026-12-10 06:39 - 10:45: cand10 soak 1 (`c10_all86_k3`), leaderboard opens

`c10_all86_k3` (86 books, 516 requests, k=3, image as built): 0 errors, no non-200, no patch failure, server peak 23250 MiB, accuracy 0.8419 (cand9 0.843), longest request 1017 s (cand9 1109 s), TPOT max 206 ms.

| run | TTFT ratio max | > 8 x | > 6 x | > 5 x | worst requests |
|---|---|---|---|---|---|
| `c10_all86_k3` | 8.0 | 1 | 3 | 9 | `next/55/0` 425 s (8.0 x), `next/55/1` 374 s (7.1 x), `next/32/2` 240 s (6.1 x) |
| `c9_all86_k3` | 7.3 | 0 | 4 | 8 | `blank/62/1` 317 s (7.3 x), `next/32/2` 275 s (7.0 x), `sum/64/0` 401 s (6.3 x) |

Same kind of worst case in both (books of 74-103k tokens that arrive while the two 247k books hold the queue), a different book ends up last in each run. Ratios use the fitted solo estimate (0.283 k + 0.00334 k^2 s), so the margin to the 10 x limit is about 20 % for cand10 and 27 % for cand9 on this scenario. Not an improvement of cand10 on this axis; it is the same policy with a different service order.

Leaderboard: opened 10:00 KST with an empty file (`rank,team` only); first row appeared at 11:16 KST (one team; whether it is ours is not known, I do not have our team name). The file holds only rank and team name, at most 10 rows. Organizers' answer (Q&A, 12-07): "개별 성능 평가 및 리더보드 반영은 12월 10일 10:00부터 가능" - whether tags pushed before that time are evaluated is not stated; no feedback in our repo as of 11:20.

## 2026-12-10 10:45 - 13:55: cand10 soak 2 (`c10_all86_k2.2`), answer variation across runs

`c10_all86_k2.2` (86 books, 516 requests, k=2.2 = sustained overload, a survival test): 0 errors, no non-200, no patch failure, server peak 23118 MiB, accuracy 0.8410.

| run | duration | longest request | requests > 3000 s | TTFT ratio > 10 x | max ratio |
|---|---|---|---|---|---|
| `c10_all86_k2.2` (cap 2700) | 11102 s | 2645 s | 0 | 81 | 14.9 |
| `c9_all86_k2.2` (cap 3000) | 12272 s | 3450 s | 21 | 247 | 28.3 |

The lower cap does what it was meant to do: the longest request stays 955 s under the client timeout instead of 150 s. Part of the 10 % shorter duration may be thermal (see the earlier note on prefill speed samples); the clock log of this run shows 870-1035 MHz at 69 C under the 280 W limit, so absolute durations of overloaded runs on this machine are not comparable to better than several percent. Requests over 10 x are expected in this scenario for every candidate; it is offered load beyond capacity.

Answers. Next/blank outputs of the cand10 soaks differ from `c9_all86_k3` in 2 of 430 (k=3) and 4 of 430 (k=2.2) requests. Checked whether that is new:

- `input_tokens` is identical for all 516 requests in every pair of the nine 86-book runs (cand7 to cand10), so the tokenizer reuse change did not alter any prompt.
- The differing answers are different model choices, not decoding artifacts ("Weald" / "the Weald", "Liverpool" / "Ronald Harvey", option D / option C).
- Pairwise next/blank differences between earlier runs: c7 k3 vs c7 k2.2 8, c8 k3 vs c8 k2.2 6, c8 vs c9 2-8, c7 vs c9 6-8, c9 k3 vs c9 k2.2 0. The same requests recur (`blank/67/0`, `blank/69/1`, `blank/124/0`, `next/136/0`, `next/102/0`, `next/25/1`, and all siblings of book 40 or 54 together when the book-level cache path differs).

So cand10 is inside the run-to-run variation every candidate has had; the 0 of 430 between the two cand9 runs was the low end of it. Per-kind means are unchanged (summary 0.349-0.352, next 0.914-0.918, blank 0.973-0.977). The open risk is the same as before and not specific to cand10: a near-tie request that flips from a right to a wrong option scores far below 60 % of the reference for that request (`next/136/0`: 1.00 -> 0.11), and whether the organizers' per-request floor tolerates that is unknown.

Decision: cand10 passes the same checks cand9 passed; submit as v0.10.0 in the 2026-12-11 slot.

## 2026-12-10 13:57 - 14:46: part H / I, why siblings of some books are late; `AISC_PRE_CKPT`; cand11 built

Question: in `c10_all86_k3` the worst TTFT ratio (8.0 x) belongs to siblings of book 55, served long after the summary of the same book had finished its prefill. Same picture for book 40 in the cand8 / cand9 soaks ("late siblings").

Correction of an earlier reading: the bench does not send requests at a fixed interval, so the timelines I first reconstructed from `seq * interval` were wrong. What follows is from the scheduler trace (`AISC_STUCK_TRACE`) of a reproduction with books 52, 54, 55, 56, 57, 62 at k=3 (`late_52_62_k3`).

Trace of book 55 (summary prompt 90309 tokens):

| request | first lookup (state hit, junction) | what happened |
|---|---|---|
| summary | (0, 0) | cold prefill, chunk ends ..., 87040, 89216, 90304, 90309 |
| sibling 1 (90511) | (0, 90240) | admitted from token 0, recomputed 90240 tokens in 63 s |
| sibling 2 (90527) | (0, 90240), 58 s later (89216, 90240), then (90240, 0) | waited for sibling 1 |
| siblings 3-5 | (90240 / 90304, 0) | waited for sibling 1 |

Books 52, 54, 56, 57, 62 in the same run: the first sibling hits at the last block boundary of the summary prompt (200896, 233920, 203456, 102272, 78912) and all siblings finish within 2 s of the summary's prefill.

Cause (read in `MambaManager` and `Scheduler._mamba_block_aligned_split`, vLLM 0.34): for the recurrent layers the engine keeps a reusable state at two positions of a cold prompt, the last cache-block boundary F = floor(L / 1088) * 1088 and the last 64-token boundary; the state at every other chunk end is transient ("the transient state overwrites this slot"). A sibling can only use a state at a position inside the shared text (<= P). Book 55: L = 90309, F = 90304, P is between 90240 and 90303, so F is 1 to 64 tokens past the shared text and nothing is reusable. The attention layers match to 90240, the recurrent layers match nothing, and upstream's junction path then computes the sibling from 0 up to the junction.

Which books: the summary question is 24-43 tokens here, so a book is affected when L mod 1088 is smaller than that: books 55 (5), 69 (9), 40 (11), 65 (23) of the 86. Book 40 is the 248k book whose siblings were 1080-1107 s late in `c9_all86_k3`; a second prefill of that book is about 4 minutes of GPU here. If a `next` question (about 250 tokens) is the first request of a book, the share of affected books would be about 250 / 1088 = 23 % (estimate from the lengths, not measured). Not every late sibling in the soaks is this: books 32, 57, 62 have a normal block position and are late for queueing reasons.

Fix tried, `AISC_PRE_CKPT=1` (`preckpt.py`): upstream keeps the state at one more position per request, `request.shared_prefix_boundary` (normally set for a sibling whose attention match is deeper than its state match; 0 for a cold request). The patch sets it for a cold prompt of 4096 tokens or more to B = F - 1088. The scheduler ends a chunk there and the state is kept. A sibling whose shared text ends anywhere in the last 1088 tokens before F resumes at B and registers the exact junction for the others.

Test, books 55, 65, 69 at k=3, control and patched, same image and dev package (`ckpt_ctl`, `ckpt_pre`):

| | control | patched |
|---|---|---|
| first sibling lookup, book 55 / 65 / 69 | (0, 90240) / (0, 69568) / (0, 81600) | (89216, 90240) / (68544, 0) / (83776, 84800) |
| sibling TTFT, first three of each book | 11-87 s | 0.2-38 s (38 s and 19 s are the wait for the summary's own prefill) |
| summary e2e, book 55 / 65 / 69 | 110 / 151 / 127 s | 67 / 52 / 72 s |
| TPOT max | 139 ms | 37 ms |
| last request e2e | 0.444 s | 0.205 s |
| next / blank answers | | 14 of 15 identical; `blank/69/0` "Rangoon" -> "the Rangoon" (same kind of near tie as "Weald" / "the Weald") |

0 errors in both. Cost of the patch for a book that does not need it: at most one extra chunk boundary in the cold prefill and one more kept state block.

**cand11** = cand10 + `AISC_PRE_CKPT=1` (image `aisc2627:cand11`, sha256:575f12e4..., built with `--build-arg AISC_C11_DEFAULT=1` on top of the cand10 arguments; environment differs from cand10 only by `AISC_PRE_CKPT=1`; package and entrypoint in the image identical to the working tree). Not pushed. Validation on the image as built started 14:47 (start check, keep-alive race, scenario matrix, segment, both 86-book soaks).

## 2026-12-10 14:47 - 18:47: cand11 validation, scenario matrix

Image as built (`aisc2627:cand11`): ready in 162 s, 23474 MiB after ready, all patches logged (`... DETOK_SUFFIX=1 PRE_CKPT=1`). All runs: 0 errors, no non-200, no patch failure, server peak 23092-23114 MiB.

| scenario | cand10 | cand11 |
|---|---|---|
| S1 k=3 | 0.1083, TTFT 3.7 x, TPOT 1.9 x, last 0.259 s | 0.1083, TTFT 3.8 x, TPOT 2.4 x, last 0.256 s |
| S2 k=1.5 | 1018 s, TTFT 6.2 x, TPOT 3.5 x | 997 s, TTFT 6.0 x, TPOT 3.1 x |
| S4 interleave | 0.1083, TTFT 5.1 x, last 0.352 s | 0.1083, TTFT 4.9 x, last 0.352 s |
| shuffle | 0.1083, TTFT mean / max 151 / 937 s (4.6 x) | 0.1083, TTFT mean / max 84 / 711 s (5.6 x) |
| S5 | 1708 s, TTFT 3.1 x | 1710 s, TTFT 3.1 x |
| S6 burst | 0.1083, TTFT 3.2 x, last 0.259 s | 0.1083, TTFT 3.3 x, last 0.256 s |
| S7 rate 0.2 | 1216 s (0.2220), TTFT 2.0 x, last 1.33 s | 1225 s (0.2205), TTFT 1.2 x, last 2.95 s |
| segment k=2.2 | 1924 s, TTFT mean / max 196 / 578 s (6.7 x) | 1791 s, TTFT mean / max 157 / 430 s (6.5 x) |

Next / blank answers cand11 vs cand10, same scenario: 449 of 450 identical (`blank/14/1` in S6, score 0.75 -> 0.60). Summary means within the usual spread.

Reading: where the first request of a book is not the summary (shuffle) or the load is above capacity (S2, segment), cand11 does less prefill work: mean TTFT 44 % lower in shuffle, runs 2-7 % shorter in S2 and segment (single runs; the thermal spread on this machine is of the same order for S2, so only the shuffle and segment differences are clearly outside it). S7 is 9 s longer with a slower last request; cand9 had 0.2196 on the same scenario, so this is inside what earlier candidates showed. No regression found; soaks continue.

Leaderboard 18:47 KST: three teams listed (ours not among them); no evaluation feedback in the repo.

## 2026-12-10 18:47 - 22:50: cand11 soak 1 (`c11_all86_k3`)

86 books, 516 requests, k=3, image as built: 0 errors, no non-200, no patch failure, server peak 23362 MiB.

| | cand10 | cand11 |
|---|---|---|
| TTFT mean / max | 122 / 1014 s | 75 / 726 s |
| TTFT ratio max, requests > 5 x | 8.0, 9 | 6.8, 3 |
| TPOT max | 206 ms | 194 ms |
| longest request | 1017 s | 726 s |
| accuracy (summary / next / blank) | 0.3523 / 0.9177 / 0.9730 | 0.3489 / 0.9177 / 0.9730 |
| next / blank answers vs `c10_all86_k3` | | 430 of 430 identical |

The four books with the block-boundary problem, worst sibling TTFT: book 55 425 -> 70 s, book 69 52 -> 1 s, book 65 37 -> 1 s, book 40 1014 -> 726 s. Remaining worst ratios (book 32 at 6.2-6.8 x) are queueing, the same requests as in the cand10 run.

Book 40 (248k tokens, 228 of the 267 blocks) is only half fixed: its three `next` siblings now finish with the summary (202 s, before 1013 s), the two `blank` siblings are still late (722-726 s). The log still shows junctions with "resume 0" for the largest books (`blank/8/0`, `blank/2/1`). Not verified by trace, my reading: these arrive after the next cold book has started; a finished request's blocks are released tail first, so the kept state blocks of the big book are the first to be reused while most of its attention blocks are still cached, and the sibling then has an attention match without a state match. That is the capacity limit of a book that fills 85 % of the pool, not the block-boundary case this patch addresses.

## 2026-12-10 22:50 - 2026-12-11 02:01: cand11 soak 2 (`c11_all86_k2.2`); submitted as v0.10.0

86 books, 516 requests, k=2.2 (sustained overload): 0 errors, no non-200, no patch failure, server peak 23364 MiB.

| | cand9 (cap 3000) | cand10 | cand11 |
|---|---|---|---|
| duration | 12272 s | 11102 s | 10936 s |
| longest request | 3450 s | 2645 s | 2219 s |
| TTFT mean / max | | 599 / 2606 s | 378 / 2179 s |
| TTFT ratio > 10 x, max | 247, 28.3 | 81, 14.9 | 8, 11.0 |
| accuracy | 0.8424 | 0.8410 | 0.8411 |

Next / blank answers: 4 of 430 differ from `c10_all86_k2.2` and 4 from `c11_all86_k3`, all among the requests that flip between runs of every candidate (`next/25/1`, `blank/67/0`, `blank/69/1`, `next/102/0`, `blank/124/0`, `next/136/0`) plus `blank/122/0`. Per-kind means: summary 0.345, next 0.918, blank 0.974.

Decision: cand11 passed every check cand10 passed (start, keep-alive race, eight scenarios, both soaks: 12 runs, 0 errors) and is better where it differs (86-book soak worst TTFT ratio 8.0 -> 6.8, overload soak requests over 10 x 81 -> 8, longest request 2645 -> 2219 s). Submitted in place of cand10.

**v0.10.0 = cand11**, pushed 2026-12-11 02:01 KST (digest sha256:955dbb4a..., image id sha256:575f12e4...). The user was away and had delegated the decision ("너가 판단하에 제출해", "정각 지나면 너가 판단하에 성능젤좋은걸로 제출하고 계속 진행해").

Leaderboard at submission time: seven teams listed, ours not among them; nothing about v0.9.0 has come back. New rows appeared about 35 minutes after midnight, which suggests evaluation is triggered by pushes made after the opening time (my inference; v0.9.0 was pushed ten hours before it).

## 2026-12-11 02:40 - 04:05: after v0.10.0. Edge of capacity, the 248k book, where decode time goes

**Leaderboard.** A new team ("NXC") appeared between 02:37 and 02:42, 36-41 minutes after our push, at rank 6 of 8; by 03:44 there were nine teams and that row was 7th. Whether NXC is our team is not known to me (the team name is not recorded anywhere in the workspace); the timing fits. States are logged in `results/leaderboard_log.txt`.

**cand11 on the sample at tighter time scales** (`c11_S1_k2.0`, `c11_S1_k2.2`): both 0.1083, 0 errors, last request 0.25 s, worst TTFT 4.6-4.7 x. cand9 had 0.1075 at k=2.0 (different thermal state, so not a clean comparison). The sample keeps up down to k=2.0.

**Book 40 (248k tokens) in cand11**, traced (`big40_k3`, books 39-42): the two `blank` siblings first see the state at B = 246976 (the extra checkpoint works), fail to get blocks five times while the summary and three `next` siblings hold the pool (228 blocks for the book plus 7 per running request, pool 267), lose the cached state when the pool turns over, and are served 40 s after their book-mates once the summary has finished, with a full hit at 248064. No second prefill of the book. So what remains for a book of this size is waiting for blocks, not wasted computation; my earlier reading (state blocks reused first) is consistent with the trace but the trace does not show which blocks were reused.

**Decode, solo** (`dec_util`, one request at a time, GPU sampled every 100 ms): summaries are long (book 32: 1166 output tokens at 26.9 ms per token, book 5: 895 at 31.4 ms), so ten summaries are about 300 s of decode in a 1662 s run here. During decode the GPU reports 99 % utilisation and 55-64 % memory utilisation: decode steps are GPU-bound (memory traffic), not waiting on the CPU.

**The local card is throttled.** In the same log the core clock is about 1000 MHz during prefill (205 W of the 280 W limit) and 620-800 MHz during decode, against 1800 MHz when idle. This looks like thermal throttling of the card (not verified which sensor). Consequences: absolute local times understate what the card could do, they drift with thermal state (seen before as 5-9 % between runs), and the ratio between this machine and the evaluation GPU is larger and less certain than a comparison of specifications suggests. GPU settings are not to be changed (user's decision), so comparisons must stay interleaved or be read with that spread.

Not pursued: MTP draft length 2 / 3 again (measured twice: 1-4 % under overload on this card, costs 10 / 13 instead of 7 blocks per running request, which hurts books above about 200k tokens).

**Request-shape check, cand11 against cand9** (`smoke_cand11.json`, `smoke_cand9.json`; 20 cases on two books: short / long prompt, streaming and not, `stream_options.include_usage`, `echo`, `stop`, `max_tokens=1`, `logprobs`, `n=2`, sampling with a seed, a list of prompts, a second book, the first book again, chat completions short and streamed, wrong model name, oversized `max_tokens`, empty prompt, non-ASCII prompt tail): every case gives the same status code, text, finish reason, usage, number of stream chunks and error body on both images. The detokenizer and tokenizer patches of cand10 / cand11 do not change any of these paths.

## 2026-12-11 04:10 - 08:21: all 86 books in shuffled order (stopped), where the system stands

`c11_all86_shuf_k3` (516 requests, request order shuffled across all 86 books, k=3) was stopped by me after 4 h 10 min, before the client finished: the queue was 76-125 waiting requests from the first hour on (server statistics: prefix cache hit rate 12-25 %, host hit rate 5-22 %), so most requests found neither their book on the GPU nor in the 64 GiB host cache and needed a cold prefill. That is offered work of roughly one book prefill per request, several times the capacity of any single-GPU system, and requests were hitting the 3600 s client limit. The client wrote its result files when I removed the server: 321 requests completed (268 of them over 10 x TTFT, 54 took more than 3000 s, longest 3585 s), **104 had already failed with the client's 3600 s timeout before I stopped the run**, and 91 are `ClientPayloadError` from streams cut by the removal. So in this scenario cand11 does produce errors: the deadline cap (2700 s) orders the queue but cannot serve more work than there is capacity for. The server log up to the stop is kept as `server_partial.log`. The planned cand10 run of the same scenario was cancelled.

What it does and does not say: the shuffle of the ten sample books (`c11_shuf_k3`, passed, mean TTFT 84 s) keeps every book within reach of the caches; a shuffle over 86 books removes locality altogether. A hidden scenario of that kind would be infeasible for the baseline as well, so I do not treat it as a design target. It is not evidence about cand11 versus cand10.

Where the remaining time goes, as far as measured: (1) cold prefill, one pass per book: on this card the non-attention part is about 0.9 s per 2176-token chunk at 1000 MHz core clock, i.e. roughly 0.5 s at the unthrottled clock against about 0.4 s for the bare matrix products, and the attention part matches the size of the product it computes (estimates from parameter counts, not profiles); (2) decode steps, GPU-bound by memory traffic; (3) decode-only steps while the next book waits for blocks (15-17 % of an overloaded run here). Each book is now prefilled once, including the block-boundary cases. I have no measured lever left above about 2 % that does not change model outputs; approximations inside the accuracy budget (skipping work for book tokens) were tried once (late-layer fill, rejected) and are the kind of technique the organizers declined to rule on.

## 2026-12-11 08:25 - 09:52: Q&A re-read, host store size under revisits (part L)

**Q&A, re-read 08:30** (details in `RULES_qna.md`): only submissions made after 12-10 10:00 KST are evaluated, so v0.9.0 never was and v0.10.0 is our first evaluated image; receipt, result and failure type go to the team's registered e-mail; the leaderboard lists only results that meet the criteria. Another team's OCI image index with attestation manifests failed "image pull / digest verification"; ours is a single-platform docker v2 manifest (checked with `docker manifest inspect -v`). The rules page counts a team's highest valid QPS over all its submissions.

**Why the shuffled 86-book run collapsed.** The host store is a pre-faulted mmap in `/dev/shm` (`shared_offload_region.py`), one row of 20.05 MB per 1088-token block. 64 GiB hold 3426 rows, about 25 books; the 89 dataset books that fit the context need 10692 rows = 200 GiB. In a shuffled order over 86 books most requests therefore found their book neither on the GPU nor in the store. The container limit is 512 GiB for memory and shm, so the store size is a free parameter that was never raised (noted on 12-07, not followed up).

**`shuf40_big_k2`**: cand11 image, `KV_OFFLOAD_GIB=192` (`--shm-size 200g`), 40 books (every other one of the 86) in shuffled request order, k=2, scheduler trace on.

| | value |
|---|---|
| start | 202 s (162 s with 64 GiB: the pre-fault runs at about 3.2 GiB/s here) |
| errors / duration | 0 / 4261 s for a last arrival at 4087 s (normalized 0.1127 of a 0.1174 ceiling) |
| hits | 34.5 % GPU, 74.8 % of the rest from the host store |
| first request of a book (40) | TTFT median 619 s, max 2691 s |
| request arriving after its book was prefilled (151) | TTFT median 577 s, p90 1239 s, max 2793 s; 146 of them above 30 s |
| TTFT above 10 x the solo estimate | 104 of 240 |
| server peak | 23473 MiB |

- The store does its job: the run finishes 174 s after the last arrival where the 86-book run with 64 GiB had 104 client timeouts (different size, so not a like-for-like comparison; the control arm with 64 GiB on these 40 books is still to run).
- The latency is still bad, and the trace says why: once a host load is tried it is admitted quickly (136 loads, median 1.8 s from the first attempt to the allocation), but the request waits its turn as if it were a cold book. Example: `0-bda27c11` (193k tokens) finds its book on the GPU at 3038 s, fails one allocation (2 blocks free), loses the GPU copy and is tried again only at 3625 s.
- So the store size and the order have to change together. Order patch written (`AISC_HOST_WARM=1` in `edf.py`, development package): a waiting request whose book is tracked as held by the host store and fits into the blocks free now (beside the reservations of prefills in flight, the rule upstream applies to a host load) goes right after the GPU-cached ones; one that does not fit stays in the cold order, because a failed allocation stops the admission loop and would hold back a cold book that fits. Unit checks against a fake scheduler in scratchpad `test_warm.py` (7 cases) pass; the existing `scripts/lab/test_edf.py` cases are unchanged.
- Entry point: `KV_OFFLOAD_TARGET_GIB` (image arg `AISC_STORE_TARGET_DEFAULT`, 64 = as before) sizes the store as min(target, free shm - 1, cgroup limit - 48, MemAvailable - 48), never below 64; checked for seven combinations of `--shm-size` / `--memory`. New script `scripts/revisit_stats.py` splits TTFT by first request of a book / arrived during its prefill / arrived after it.

cand11 on the ten sample books, same split (`c11_S4_k3`, `c11_shuf_k3`): requests arriving after their book's prefill have a median of 0.4 / 0.6 s but p90 98 / 101 s and max 434 / 142 s (11 and 9 of 43 above 30 s). Runs with the order patch on these two scenarios and on the 40 shuffled books are queued.

## 2026-12-11 09:52 - 12:13: host-warm order, first version (part M), and why it needs a guard

All on the cand11 image with the development package mounted (`AISC_HOST_WARM=1`, scheduler trace). First version of the rule: a request whose book is in the host store goes right after the GPU-cached ones whenever its book fits into the free blocks beside the reservations in flight.

| run | errors | duration | TTFT mean / max | requests arriving after their book's prefill: median / p90 / max / above 30 s | first request of a book: median / max | above 10 x |
|---|---|---|---|---|---|---|
| `c11_S4_k3` (cand11) | 0 | 1662 s | 114 / 935 s | 0.4 / 98 / 434 s, 11 of 43 | 277 / 935 s | 0 |
| `hw_S4_k3` | 0 | 1662 s | 104 / 920 s | 0.4 / 73 / 146 s, 10 of 43 | 279 / 920 s | 0 |
| `c11_shuf_k3` (cand11) | 0 | 1663 s | 84 / 711 s | 0.6 / 101 / 142 s, 9 of 43 | 139 / 711 s | 0 |
| `hw_shuf_k3` | 0 | 1663 s | 76 / 685 s | 0.5 / 65 / 131 s, 7 of 43 | 123 / 685 s | 0 |
| `shuf40_big_k2` (cand11, store 192 GiB) | 0 | 4261 s | 813 / 2793 s | 577 / 1239 / 2793 s, 146 of 151 | 619 / 2691 s | 104 of 240 |
| `shuf40_bighw_k2` (same + order patch) | 0 | 4219 s | 438 / 3157 s | 54 / 155 / 1336 s, 104 of 148 | 626 / **3157 s** | 27 of 240 |

- Ten books (store size irrelevant, everything fits in 64 GiB): small gain, no regression, all 50 next / blank answers identical to cand11 in both scenarios. The remaining late revisits are not an ordering problem. Traced in `hw_S4_k3`: `en_sum_next/32/1` (68 blocks) is at the head of the queue on arrival and is refused with 130 blocks free, because the cold prefill in flight still has more than that reserved; it is served 93 s later when that prefill ends. The pool holds about two books, and a cold prefill reserves its whole book.
- Forty books: with the store alone the revisits wait like cold books (median 577 s); with the order patch the median is 54 s, requests above 10 x drop from 104 to 27, and the run ends 42 s earlier.
- **But the longest wait grew to 3157 s** (client limit 3600 s). Trace: the 204k-token book `en_sum_blank/56/1` reaches the head of the cold order at 3609 s and then fails 70 allocations over 110 s; two other long books before it failed for 232 s and 72 s. A long cold book needs the pool nearly empty, and the stream of promoted host-warm requests keeps it occupied. Without the patch the same books fail for about 3 s, because everything else waits behind them.
- Guard added (second version, in the repository's `edf.py`): a host-warm request goes ahead only if the next cold book still fits beside it, or a cold prefill is in flight that will outlast it (at least 8 blocks still reserved for `max_tokens` <= 256, at least 64 for a longer answer). With nothing in flight and a cold book waiting for room, nothing is promoted and the pool drains. `scripts/lab/test_warm.py` (11 cases) passes.

**cand12** built (image `aisc2627:cand12`, sha256:8f10148f..., not pushed) = cand11 + `KV_OFFLOAD_TARGET_GIB=256` (`AISC_STORE_TARGET_DEFAULT=256`) + `AISC_HOST_WARM=1` (`AISC_C12_DEFAULT=1`) with the guard. `shuf40_c12_k2` runs the forty shuffled books on it as built (shm 200g, so the entry point sizes the store itself).

## 2026-12-11 12:13 - 13:40: the guard is too strict (part N), third version of the rule

`shuf40_c12_k2`: cand12 as built (sha256:8f10148f..., guard as above), same forty shuffled books, `--shm-size 200g` (the entry point chose the store size itself: 186 GiB here).

| run | errors | duration | TTFT mean / max | requests arriving after their book's prefill: median / p90 / max / above 30 s | first request of a book: median / max | above 10 x |
|---|---|---|---|---|---|---|
| `shuf40_big_k2` (store only) | 0 | 4261 s | 813 / 2793 s | 577 / 1239 / 2793 s, 146 of 151 | 619 / 2691 s | 104 of 240 |
| `shuf40_bighw_k2` (first version: whatever fits) | 0 | 4219 s | 438 / 3157 s | 54 / 155 / 1336 s, 104 of 148 | 626 / 3157 s | 27 of 240 |
| `shuf40_c12_k2` (second version: guard) | 0 | 4343 s | 856 / 2922 s | 564 / 1297 / 2922 s, 144 of 150 | 631 / 2798 s | 97 of 240 |

- The guard removes the starvation (longest wait back to 2922 s) and with it the whole gain: about 20 promotions in the run against more than 100 with the first version, revisit median 564 s.
- Why, from the allocation trace: a waiting request at the head of the queue that fails to allocate is the normal state of this server under load, not an exception. Sum over requests of (last failed allocation - first failed allocation): 3614 s of the 4343 s run here, 1652 s of 4219 s with the first version. The head cold book is waiting for room most of the time, and during exactly that time the guard forbids a host copy ("the next cold book does not fit beside it, nothing in flight"). The first version's gain came from using the free blocks during those waits. The second condition of the guard was also wrong in scale: "at least 64 blocks still reserved" excludes the whole prefill of an average book (70 to 120 blocks in total).
- Third version (repository `edf.py`, image rebuilt: sha256:475fab11...): a host copy that fits goes ahead unless it takes room the next cold book needs and one of these holds:
  - the cold book could start right now (it fits and no cold prefill is in flight): the cold book goes first, the host copy follows as soon as the prefill is in flight and room is left;
  - the cold book has been held at the head, without room and with no prefill running, for its allowance: `AISC_HOST_WARM_HOLD` (0.25) x its own solo prefill time, at least 5 s (about 10 s for a 75k-token book, 50 s for 204k at the local 0.3 s per unit). Then the pool drains for it;
  - the cold book is at its `AISC_EDF_CAP` start time (arrival + 2700 s - solo time): no hold at all, as without the patch.
- `scripts/lab/test_warm.py` rewritten for the third version (cases C, E, K, L: allowance of 35 one-second steps for a 150k book, fresh allowance per cold request, cap start time); `test_edf.py` unchanged and passing. `shuf40_c12c_k2` runs the same forty books on the rebuilt image.

## 2026-12-11 13:40 - 12-12 03:50: third and fourth host-warm rule, v0.10.1

| run (cand12 image + development package, forty shuffled books, k=2) | errors | duration | revisits: median / p90 / max | first request of a book: median / max | above 10 x | longest request |
|---|---|---|---|---|---|---|
| `shuf40_c12c_k2` (third rule: hold allowance) | 0 | 4291 s | 302 / 1197 / 3227 s | 640 / 2703 s | 56 of 240 | 3227 s |
| `shuf40_c12d_k2` (same, queue snapshots on) | 0 | 4244 s | 256 / 1048 / 3191 s | 620 / 2641 s | 49 of 240 | 3191 s |

- The middle ground keeps about half the gain, but the longest wait is now the worst of all versions, and it is the same request in all four runs: `en_sum_blank/54/0`, a revisit of the 234k-token book. Queue snapshots (`AISC_EDF_DEBUG=1`, one line every 20 s) show it sitting at the end of the deadline order for about 2700 s while later, smaller cold books with earlier deadlines pass it; by the time its deadline comes, the books in front of it are late as well. It is too large to fit beside anything, so it is never a host-warm candidate itself; every host copy that goes ahead delays the whole cold line and the end of the line pays.
- Fourth rule (repository `edf.py`, image `aisc2627:cand12` rebuilt, sha256:ef2f2220...): additionally, no host copy goes ahead while any request that stays in the cold order is past its deadline (which includes the cap start time). `test_warm.py` case L. `shuf40_c12e_k2` is running.

**v0.10.1** pushed 2026-12-12 03:49 KST at the user's request ("지금 제일 괜찮은 모델을 제출"): the cand11 image unchanged (same digest as v0.10.0, sha256:955dbb4a...), because cand12 has not been validated. v0.10.0 does not appear on the leaderboard under a name the user recognizes.

## 2026-12-12 03:50 - 04:15: v0.10.0 failed on the evaluation server (GPU memory at startup), cand13

Organizers' mail (2026-12-11 03:36 KST, team YunS, v0.10.0): evaluation failed, "실행 중 GPU 메모리 부족": the submission tried to allocate a KV cache larger than the free GPU memory of the evaluation card, the server never started. No score. v0.10.1 (pushed 12-12 03:49, before the mail was read) is the same image and will fail the same way.

Why it passed here: the fixed pool (`--kv-cache-memory-bytes` 5.0 GiB) was sized on the 3090, where 22.48 GiB is free at start and the server peaks at 23096 MiB, i.e. about 0.7 GiB to spare. On the evaluation card either less is free at start or the same configuration needs more (A100: other kernels and workspaces), and 0.7 GiB was not enough. Every image since cand4 had this fixed pool; v0.10.0 was the first one evaluated.

Startup sizing measured on the 3090 with vLLM sizing the pool itself (no `--kv-cache-memory-bytes`, `--max-model-len -1` = shorten the context instead of refusing to start):

| image / setting | free at start | KV pool after warm-up | max-model-len |
|---|---|---|---|
| MTP on, reserve 1.0 GiB | 22.63 GiB | 211 blocks, 3.94 GiB | 218688 (the 234k books would be refused) |
| MTP on, reserve 0.5 GiB | 22.67 GiB | 213 blocks, 3.98 GiB | 220864 |
| MTP off, reserve 0.5 GiB | 22.65 GiB | 300 blocks, 4.98 GiB | 262144 (318k tokens) |
| MTP off, reserve 0.5 GiB, 1 GiB held by another process | 21.37 GiB | 224 blocks, 3.72 GiB | 236096 (longest dataset request 234692 + answer) |

vLLM's own sizing is about 1 GiB more conservative than the fixed pool with MTP (it keeps 0.89 GiB for transient activations and sizes after CUDA-graph capture and warm-up); with MTP on it cannot hold the longest books on a 3090-sized budget. MTP off saves 0.52 GiB of non-KV memory and makes a block 17 MiB instead of 19.2 MiB.

**cand13** (image `aisc2627:cand13`, sha256:149d9182...) = cand11 with `AISC_MTP_DEFAULT=0`, no fixed KV pool, `--max-model-len -1`, budget min(free, 23.5 GiB) - 0.5 GiB. The KV pool is now measured on the card it runs on. Validation `val_c13.sh` (S1, segment k=2.2 and S1 with 1 GiB held, S2, S4, both 86-book soaks) started 04:13.

### 2026-12-12 07:00: cand13 validation, first results

- `c13_S1_k3` is invalid: the bench client of the killed cand12 run (`shuf40_c12e_k2`) was still alive and sent ~160 extra
  requests to port 8000 until 05:10 (server saw 223 completions instead of 61). The EDF gate switched on at once and the
  208k book waited 2676 s. Re-run queued as `c13_S1_k3b` after the matrix (`val_c13b.sh`, refuses to start if another
  bench client is alive). Lesson: when killing a run, also kill its `bench_scaled.py`.
- Clean runs, all 0 errors and no non-200:

| run | req/s | accuracy | TTFT max | worst TTFT ratio (size-aware), > 10 x | TPOT max | vs cand11 |
|---|---|---|---|---|---|---|
| `c13_seg_k2.2_occ` (1 GiB hogged, max len 236096) | 0.0446 | 0.8578 | 1170 s | 9.9 x, 0 | 481 ms | - |
| `c13_S2_k1.5` | 0.0624 | 0.8531 | 305 s | 5.2 x, 0 | 357 ms | c11 0.0602, 6.0 x |
| `c13_S4_k3` | 0.0361 | 0.8523 | 890 s | 4.4 x, 0 | 389 ms | c11 0.0361, 4.9 x |

- TPOT max roughly doubles without MTP (163-224 ms -> 357-481 ms); worst TPOT/solo stays 4.9-5.4 x.

### 2026-12-12 14:20: cand13 soak results

| run | errors | req/s | accuracy | TTFT mean / max | worst TTFT ratio (size-aware), > 10 x | TPOT max | server peak |
|---|---|---|---|---|---|---|---|
| `c13_S1_k3_occ` (1 GiB hogged, max len 236096) | 0 of 60 | 0.0361 | 0.8542 | 27 / 133 s | 3.3 x, 0 | 181 ms | 21029 MiB |
| `c11_all86_k3` | 0 of 516 | 0.0358 | 0.8413 | 75 / 726 s | 6.8 x, 0 | 194 ms | 23362 MiB |
| `c13_all86_k3` | 0 of 516 | 0.0358 | 0.8386 | 76 / 842 s | 5.5 x, 0 | 436 ms | 22365 MiB |
| `c11_all86_k2.2` | 0 of 516 | 0.0472 | 0.8411 | 378 / 2179 s | 11.0 x, 8 | 299 ms | 23364 MiB |
| `c13_all86_k2.2` | 0 of 516 | 0.0474 | 0.8416 | 356 / 2212 s | 11.7 x, 32 | 383 ms | 22780 MiB |

- No errors anywhere; throughput equal to cand11. Under the k=2.2 overload more requests cross 10 x (32 vs 8):
  without MTP decode is slower, so the overload backlog is a little worse.
- Next idea (cand14): turn MTP on at start when the measured budget leaves room for a >= 236k-token pool with MTP
  (locally free 22.65 GiB would give ~253k), otherwise keep it off.

### 2026-12-13 00:04: cand13 submitted as v0.11.0

- Final check `c13_S1_k3b` (clean re-run): 0 of 60 errors, 0.0361 req/s, accuracy 0.8534, TTFT max 138 s
  (cand11 147 s), worst ratio 2.6 x, pool 327,945 tokens (free 22.80 GiB at start).
- All cand13 runs: 0 errors, 0 non-200, max-model-len >= 236096 (with 1 GiB hogged), longest request 2248 s.
- Pushed `aisc2627:cand13` (image sha256:149d9182...) as `v0.11.0`, manifest digest sha256:eb68745a...,
  single-platform docker v2 manifest. Build:
  `docker build -t aisc2627:cand13 --build-arg AISC_MTP_DEFAULT=0 --build-arg AISC_SJF_DEFAULT=1 --build-arg AISC_FAST_DEFAULT=1 --build-arg AISC_C8_DEFAULT=1 --build-arg AISC_PMU_DEFAULT=64 --build-arg AISC_C9_DEFAULT=1 --build-arg AISC_EDF_CAP_DEFAULT=2700 --build-arg AISC_C10_DEFAULT=1 --build-arg AISC_C11_DEFAULT=1 .`

### 2026-12-13 00:30 - : cand14 = cand13 + `AISC_MTP=auto` (entrypoint)

Entrypoint: with `AISC_MTP=auto` and usable budget >= `AISC_MTP_TRY_GIB` (22.4), start vLLM with MTP in its own
session, read "Maximum concurrency for N tokens per request" from its log (engine init, before the API port opens);
N >= `AISC_MIN_MODEL_LEN` (236096) -> keep it, else stop the session, wait for the GPU memory, start without MTP.
Startup tests (`start_c14.sh`, results `s14_*`), all reached ready:

| test | path | max-model-len | startup |
|---|---|---|---|
| `s14_fallback` (try threshold 0) | MTP tried: N = 219776 < 236096 -> restart without MTP, pool 319k | 262144 | 197 s |
| `s14_mtpok` (min len 200000) | MTP kept | 227392 | 162 s |
| `s14_default` | usable 22.28 < 22.4, MTP not tried | 262144 | 141 s |
| `s14_res0` (reserve 0, usable 22.80) | MTP tried: N = 228480 -> restart without MTP | 262144 | 262 s |

- MTP costs ~1.0 GiB of non-KV memory (free after warm-up 5.98 vs 7.0 GiB at the same start), not 0.5. On the
  3090 the pool is bounded by physical free memory, so reserve 0 does not help MTP (220 vs 219 blocks).
- Extrapolated to the eval card (usable 23.0 GiB if free >= 23.5): MTP pool ~4.3 GiB = ~240k tokens vs ~340k
  without MTP. Whether MTP with the small pool is better is measured next (`val_c14m.sh`: S2 k=1.5 and S1 k=2,
  MTP on with ~220k pool vs cand13).

## 2026-12-14: v0.11.0 failure reason, cand14 (TPOT guard) rejected, cand15 / cand16

**Organizers' reply on v0.11.0 (16:04 KST):** "제한 시간을 초과하였습니다" - about 2 % of the requests were not finished within the evaluation time limit; of the finished requests about 100 % pass accuracy and about 30 % pass the latency SLO. Score shown: 0.0352 req/s (fits 516 requests and a 4 h limit: 507 / 14400 s). So the server was far behind the offered load on the evaluation machine; it was not a matter of a few TPOT outliers.

**cand14 = cand13 + `AISC_MTP=auto` + TPOT guard (`tpotguard.py`): rejected.**
- First build crashed the engine (sorting the per-bucket log with a `None` key). Fixed, and the guard now switches itself off on any internal error instead of taking the engine down.
- Rebuilt guard, MTP off locally: S2 k=1.5 0.0521 req/s, TPOT max 500 ms (cand13 0.0624 / 357 ms); S1 k=2 0.053, TPOT max 460 ms (cand13 0.0541 / 341 ms). The step-time estimate taken from the spacing of `schedule()` calls is wrong (decode "step" 0.6-1.1 s logged, real 60 ms), so the holds land in the wrong places. Guard left in the tree, default off (`AISC_C14_DEFAULT=0`).

**Prefill interval without MTP** (cand13 image, S2 k=1.5): interval 3 gives 0.0632 req/s, TPOT max 299 ms, 2 requests > 250 ms (interval 2: 0.0624, 357 ms, 15 requests). `--long-prefill-token-threshold 1088`: 0.0383 req/s, TPOT max 465 ms - dropped.

**cand15 = cand13 + `AISC_MTP=auto` + interval 3 when MTP is off** (`AISC_PSI_MTP=2`, `AISC_PSI_NOMTP=3`; image sha256:2b6c1fba...):

| run | errors | req/s | TTFT ratio max / > 10 x | TPOT max / > 250 ms |
|---|---|---|---|---|
| start, MTP kept (`AISC_MTP_TRY_GIB=0`, min len 100000) | ready 162 s, interval 2 | | | |
| start, default (3090: MTP off) | ready 142 s, interval 3 | | | |
| `c15_S2_k1.5` | 0 | 0.0553 (GPU at 615 MHz) | 6.1 / 0 | 307 ms |
| `c15_all86_k3` | 0 | 0.0357 | 6.1 / 0 | 465 ms / 7 (cand13: 436 ms / 48) |

**Reproducing the evaluation load.** `c15_all86_k1` (all 86 books in book order at the sample client's real 0.1 req/s, 3090): 315 of 516 requests done after 50 min, 17 % of the prompt tokens computed, the rest served from the GPU and host caches; stopped there. A server that slow still follows book order, so book order does not explain a 4 h overrun on an A100. Shuffled order does: on 12-11 `c11_all86_shuf_k3` collapsed with 104 client timeouts because the 64 GiB host store (about 25 books) cannot hold the working set and books are recomputed.

**cand16 = cand15 + host KV store target 256 GiB** (`AISC_STORE_TARGET_DEFAULT=256`; the entry point takes min(target, free /dev/shm - 1, cgroup limit - 48, MemAvailable - 48), never below 64; no host-warm ordering). Local store 193 GiB (`--shm-size 200g`), ready in 182 s (pre-fault 3.4 GiB/s; the store is created after the "Maximum concurrency" line, so the MTP trial does not pay for it twice).

| run (86 books, shuffled, k=3) | finished | client timeouts | > 10 x TTFT | prompt tokens computed |
|---|---|---|---|---|
| `c11_all86_shuf_k3` (64 GiB store, 12-11) | no (stopped at 4 h 10 min, 321 done) | 104 (+ 91 cut by the stop) | 268 of 321 | most (host hit rate 5-22 %) |
| `c16_all86_shuf_k3` (193 GiB store) | yes, 14383 s | **19** | 253 of 516 | 13.3 M of 66.0 M (unique book text: 11.7 M) |

- By arrival order: requests 1-258 carry all 19 timeouts and a median TTFT ratio of 10-27 (the first visit of every book falls into the first 1-2 h, more cold prefill than this throttled 3090 can do; all 19 timeouts are first visits of 208k-255k-token books); requests 345-516: median TTFT 1-27 s, ratio 0.0-0.3, nothing above 10 x. Waiting queue 98 -> 25 -> 0 while the host hit rate went 32 % -> 61 % -> 74 %.
- `c16_S2_k1.5` (book order): 0 errors, 0.0607 req/s, TTFT ratio max 4.8, TPOT max 284 ms.
- GPU memory: the shuffled run had a spike to 23229 MiB for the server (steady 22354 MiB), 0.48 GiB above the usable budget. On the evaluation card that would be about 23.5 GiB of the 24 GiB cap, so **cand16b** lowers `GPU_BUDGET_GIB` from 23.5 to 23.2 (image sha256:128bdde5...; identical on the 3090, where free memory is 22.7 GiB). `c16b_S2_k1.5`: 0 errors, 0.0602 req/s, TTFT ratio max 4.9, TPOT max 279 ms, ready 182 s.

**v0.12.0 = cand16b, pushed 2026-12-14 23:04 KST** (image sha256:128bdde5..., manifest digest sha256:551b6b45..., single-platform docker v2). Submitted with 19 client timeouts in the local shuffled 86-book run on record (all first visits of the longest books on the throttled 3090); book-order runs have 0 errors. `c16b_all86_k3` (book-order soak of the pushed image) was still running at push time.

## 2026-12-15: v0.12.0 result, cand18 = v0.12.1

**v0.12.0 result (mail 00:25 KST, about 1.5 h after the push): failed on per-request accuracy.** 0.0443 req/s, every request completed without errors (the time-limit failure of v0.11.0 is gone), but about 8 % of the requests were below the per-request floor (score >= 0.6 x reference); mean accuracy "close to" the criterion; latency not named as a failure.

Diagnosis: `AISC_MIN_MODEL_LEN` was 236096 because I had the longest dataset request down as 234692 tokens. The local 86 books go up to **255371** tokens (book 8; 24 requests are above 236096: books 2, 40, 139, 8). On the evaluation card `AISC_MTP=auto` kept MTP with a context shorter than 262144, so vLLM refused the longest books ("This model's maximum context length is ...", HTTP 400) and they scored 0. 8 % of 516 is about 42 requests = 7 books. The 3090 never takes the MTP path under load (usable 22.2 GiB < 22.4), so no local run could show it. Rule from now on: the server always offers the full 262144-token context.

`c16b_all86_k3` (pushed v0.12.0 image, book order, MTP off locally): 0 errors, 0.0357 req/s, TTFT ratio max 5.9 / none above 10 x, TPOT max 258 ms / 1 above 250 ms (cand13: 436 ms / 48), accuracy 0.8366.

**cand18 = cand16b with MTP off** (`AISC_MTP_DEFAULT=0`; image sha256:c3757223...; entry point default `AISC_MIN_MODEL_LEN` is now 262144 for the auto mode). Same path as every local cand15 / cand16 run.

| run | errors / non-200 | max-model-len | req/s | TTFT ratio max | TPOT max |
|---|---|---|---|---|---|
| `c18_long4_k3` (books 8, 40, 139, 2: 24 requests of 241k-255k tokens) | 0 / 0 | 262144 | 0.0213 | 2.8 | 154 ms |
| `c18_S2_k1.5` | 0 / 0 | 262144 | 0.0596 | 5.2 | 324 ms |

**v0.12.1 = cand18, pushed 2026-12-15 03:07 KST** (manifest digest sha256:e33ebf4e..., single-platform docker v2).

## 2026-12-15: engine crash (Xid 31) in cand18 = v0.12.1 on the shuffled 40-book run

Scenario: 40 books (every second one of the 86), visits shuffled, k=4, `--shm-size 200g` (host store 193 GiB).
cand18 crashed 3 of 3 times, after 17, 39 and 46 min: "CUDA error: an illegal memory access" /
CUBLAS_STATUS_EXECUTION_FAILED surfacing in the next GEMM; kernel log: Xid 31, MMU fault, ENGINE GRAPHICS,
FAULT_PDE, twice a read and once a write. Never seen before on book-order runs, on the 86-book shuffled run at k=3
(4 h, cand16) or at a 64 GiB store.

What is known:
- The faulting addresses (0x7d1e_16300000 R, 0x7b46_fdd04000 W, 0x7a6d_0acca000 R) are HOST virtual addresses:
  device memory lives at 0x2_04a00000..0x4_c4000000 in this process, the offload mmap, the pinned embedding table
  and the glibc arenas at 0x7a38..0x7a6e. For the third crash `/proc/<pid>/maps` was captured: the address is inside
  a glibc arena reserve, 18.5 GiB past the end of the offload region (0x7a382a700000-0x7a686a000000), and the pinned
  embedding table (EMBED_UVA, 2 GiB mapping) starts exactly at the end of the offload region. So a compute-engine
  kernel dereferenced host pointer + offset where nothing is mapped on the GPU: an offload copy with a host block
  address outside the region, or the embedding gather with an index far out of range (reads only), or a pinned
  buffer that was unmapped while still in use.
- Common to the three crashing steps: a sibling resuming mid-block (FINE_HITS junction, 35-43 scheduled tokens),
  `kv_cache_block_copies` of 3 blocks, a store job for those blocks, a host->GPU load in flight. GPU block ids all
  inside the pool; GPU memory flat.
- The Triton swap kernel is NOT involved: `_select_swap_blocks_fn` never selects it here (max page size above its
  threshold). The `AISC_NO_TRITON_SWAP` patch (cand19) was a no-op and has been removed; cand19 crashed the same way.
- d3: cand18 with `CUDA_LAUNCH_BLOCKING=1` ran the same scenario for 98 min (177 requests returned, 0 non-200, no Xid)
  until it was stopped by hand, i.e. about twice as long as the longest of the three crashing runs: points at a
  timing-dependent cause (not proof: roughly a 5 % chance if the crash times were exponential with the same mean).

Diagnostic image cand20 = cand18 + `AISC_XFER_CHECK` (default off): every offload transfer's descriptors are
checked against the registered host region before submission and logged if outside; the embedding table address is
logged. Next: same scenario with cand20 and `AISC_XFER_CHECK=1`.

d4 (cand20, `AISC_XFER_CHECK=1`): crashed after 20 min, Xid 31 write fault at 0x7a32_86c60000.
- 0 bad descriptors in every transfer submitted before the crash: host addresses always inside the registered
  region [0x7a014a700000, 0x7a318a000000), device addresses in [0x302220000, 0x4b3400000). Wrong offload addresses
  at submission time are ruled out.
- Embedding table at 0x7a318a000000 (2 GiB mapping); the fault is 3.95 GiB above its base and is a write: not the
  embedding gather.
- The address is again inside a glibc thread arena that had only 132 KiB committed in the last map snapshot
  (arena 0x7a3284000000, fault 44.4 MiB into it; third crash: arena 0x7a6d08000000, fault 44.8 MiB into it).
  Same offset in two processes: some thread transiently holds ~45-50 MiB of malloc'ed buffers that the GPU reads
  or writes, and they are gone (heap trimmed) when the kernel touches them. 3 KV blocks are 51 MiB (17 MiB each),
  the crashing steps all had a 3-block store.
- All four tracebacks end in the same place, the second cuBLAS call of a GDN layer (`in_proj_ba`, sequential
  branch of `execute_in_parallel`), i.e. where the pending asynchronous error is first checked.
Working hypothesis: the driver's batched copy (`cuMemcpyBatchAsync`, used by `swap_blocks_batch`) stages through
host buffers of a driver thread and loses a race. Test d5: cand21 = cand20 + `AISC_XFER_MODE=loop`, which submits
the same copies as individual `cudaMemcpyAsync` calls on the same stream (same ordering and asynchrony).

d5 (cand21, `AISC_XFER_MODE=loop`): crashed after 18 min (read fault at 0x7fc6_7e300000, again 0 bad descriptors).
The batched-copy hypothesis is wrong; the offload copies are not the cause.

Pattern over the five recorded fault addresses: the low 20 bits are a multiple of 4096 * 4 bytes (token positions
0, 4096, 98304, 206848 as int32), the rest moves in 1 MiB steps. `RequestState.all_token_ids` is a
(max_num_reqs, max_model_len) int32 `StagedWriteTensor` kept in pinned HOST memory and accessed by GPU kernels in
place (UVA): row stride 262144 * 4 = 1 MiB. So a kernel reads/writes row r of that table with r far out of range.

Mechanism (vllm/v1/worker/gpu/buffer_utils.py, model_runner.py): `StagedWriteTensor.apply_write` launches a
kernel that reads its row indices, starts, lengths and contents from `UvaBufferPool` buffers (pinned host memory,
2 buffers per tensor, used alternately: "callers must retire a slot's GPU readers before reuse"). A step with
`total_num_scheduled_tokens == 0` returns from `execute_model` right after launching those kernels, without waiting
for the GPU, so several such steps during one long forward pass rewrite (or reallocate, when a longer prompt
arrives) a buffer whose reader is still queued. That needs new requests / block-table updates arriving in
token-less steps while the GPU is busy: 4x arrival rate, slow throttled GPU, requests parked on host->GPU loads -
the "KV fetch in progress" seen in every crashing step. CUDA_LAUNCH_BLOCKING hides it because the reader runs at
launch.

cand22 = cand21 + `AISC_SLOT_GUARD` (default on): record an event at the start of every `execute_model`, and at
the start of step k wait for the event of step k-1 (everything launched up to step k-2 has then completed, so the
buffers used by step k-2 can be reused). It logs how often it had to wait. Test d6: same scenario, no other flags.

d6 (cand22, `AISC_SLOT_GUARD=1`): crashed after 18 min with 0 early buffer reuses detected -> the staging-buffer
reuse hypothesis above is NOT confirmed (the guard stays in the code, default off). The "1 MiB rows + token
position" reading of the fault addresses was over-interpretation: fault addresses are page aligned anyway.
d7 (cand18, `AISC_DCE=0 AISC_ATTN_BF16=0 AISC_DCE_MTP_TAIL=0`): crashed after 18 min -> not my GPU-side patches.

Solid facts so far:
- The crash is deterministic in the workload: d5, d6, d7 died at the same point (31 requests returned, ~18 min):
  a step with two prefilling requests - a sibling resuming at a junction with 35 tokens (block index 93) and a
  1088-token chunk of another request - `kv_cache_block_copies` of 3 [src, dst] pairs, and a store job for the 4
  blocks at index 93 of the resuming request. All earlier crashes had the same shape (35-43 tokens + 3 copies).
- Ruled out: Triton swap kernel, wrong offload descriptors, `cuMemcpyBatchAsync`, cross-step staging-buffer reuse,
  DCE / ATTN_BF16 / MTP_TAIL. CUDA_LAUNCH_BLOCKING=1 survived 98 min.
Next: the copy-on-write block copy (`copy_kv_cache_blocks_inplace`) is in every crashing step and is a rare path
(the tail block must still be referenced by another request). cand23 = + `AISC_COW_DIAG` (logs every call and the
geometry of the tensors it runs over; `=sync` synchronizes around it). d8: `AISC_COW_DIAG=1`.

d8 (cand23, `AISC_COW_DIAG=1`): crashed at the same point. The copy-on-write copy ran 15 times without harm
before the crashing step (call #16), all tensors on the device, whole-storage path, ids in range: the copy itself
is fine.
d10 (cand24, `AISC_UVA_SLOTS=16`): crashed at the same point -> staging-buffer reuse is ruled out as a family
(within a step as well).
Crash step in detail (d8): no new requests; cached B = (num_computed_tokens 101888, no new block ids, 35 tokens),
cached A = (num_computed_tokens 2176, one new block per group, 1088 tokens); copies [60->162, 61->158, 62->70];
store job for B's blocks [162, 158, 70, 118] at block index 93. A is a request of a cold book that TRAILS an
in-flight request of the same book ("fine_hits: junction #2 at 2176 (resume 0, prompt 122396)" ... "#10 at 5440"):
the first time in the run that two requests of one cold book overlap. B gets a copy-on-write although it is not
new to the runner and receives no block-table update in that step -> check whether the runner's view of B (block
table, GPU-side num_computed_tokens) still matches the scheduler's. d11: cand25 `AISC_NCT_SYNC=1` (logs every
running request whose num_computed_tokens the scheduler changed other than by the tokens it scheduled).
cand26 adds a per-step trace of new/cached requests and their blocks for steps that add a request or copy blocks.

d12 (cand26, trace + `AISC_NCT_SYNC=1`): crashed at the same point (step 2663 of the engine). Reading the trace:
- KV groups 0-2 are the GDN (recurrent state) groups, group 3 is attention; only group-3 blocks are zeroed. The
  "copies" of the crashing steps are the MambaManager path for a RUNNING request with a partial hit ("the worker
  block table of a running request is append-only, so the request must stay on source_block; move the cache entry
  to cow_block"): the state at the junction is copied to a fresh block that becomes the cache entry (and is stored
  to the host), the request keeps writing its own block. Block ids that looked reused are GDN state blocks that
  were legitimately released as the request advanced. Nothing inconsistent on the scheduler side.
- The same kind of step (final 27-42 token chunk of a running request with 3 state copies + another request's
  1088-token chunk) ran before without a crash (e.g. steps 2532, 2604); the 16th one crashes.
- No real discontinuity of num_computed_tokens among the logged cases (the detector's bookkeeping gave false
  positives for requests that skip steps; to be fixed if needed again).
- The error always surfaces at the second cuBLAS call of the forward pass, so the faulting kernel runs right at
  the start of that step: block zeroing, the state copy, staged writes, input preparation (reads the host-resident
  token table), the embedding gather (host-resident table), first norm / GEMM.
cand27: `AISC_COW_DIAG=phase` synchronizes after every phase and after every module of the forward pass in a step
that copies blocks and in the following one, and reads back the GPU-side request state. d13 running.

d13 (cand27, `AISC_COW_DIAG=phase`): **no crash**. Stopped by hand after 47 min, 72 requests returned, 97
synchronized steps, 0 Xid (d5-d12 all died at 18 min / 31 requests). GPU-side request state read back in those
steps always matched the CPU side (`nct_cpu == nct_gpu`). Together with the 98-min `CUDA_LAUNCH_BLOCKING=1` run
this makes it a timing race around the steps that copy state blocks, not wrong data computed by the scheduler.

Address re-check against the d12 map snapshot: pinned host memory is `rw-s /dev/zero` (cudaHostAlloc; 23 mappings,
2.2 GiB with the embedding table), so glibc arenas are never GPU-mapped. The three big `---p` regions (4024 MiB at
0x2_04a00000, 7200 MiB at 0x3_02000000, 13440 MiB at 0x778a_2e000000; 24.6 GiB in total = the GPU's memory) are
the driver's address reservations for device memory, i.e. part of the device memory has "host-looking" addresses.
The d12 fault (0x778d_c7f24000, read) is 1.3 GiB above the end of the third one, in a fully `---p` 64 MiB region.
All 8 KV storages are in the second region. The earlier "45-50 MiB of malloc'ed buffers in a thread arena" reading
does not hold (d12's offset is different).

Next: bisect the synchronization points with `AISC_PHASE_MASK` (cand28: 1 step start, 2 before update_requests,
4 after update_requests, 8 input preparation, 16 every module, 32 post-update / step end; `AISC_PHASE_NEXT=0` =
copy step only). cand29 also logs the allocator's device-level counters (`num_device_alloc`, `num_device_free`,
`num_alloc_retries`) whenever they change, to test "cached device memory released while kernels that use it are
still queued".
- d14 (cand28, mask 7, copy step only):
  stopped by hand after 6 min (no result) when the lead below looked more specific.
- d15 (cand30, `AISC_COW_DIAG=1 AISC_EC_SYNC=log VLLM_DEBUG_WORKSPACE=1`): crashed at the same step 2663 (10:49:53,
  read fault at 0x7030_0ff14000). **No allocator activity at the crash**: `num_device_free` stayed at 172 from startup
  (reserved 16.4 GiB, far below any cap), 0 run-time `empty_cache()` calls, workspace locked with no sizes. So
  "cached device memory released under queued kernels" is refuted as well.

## 2026-12-15: v0.12.1 evaluation result and what the three evaluated scores say

Mail 07:04 KST: **failed on the latency SLO**. 0.036 req/s, 0 errors, all requests completed, mean accuracy passed,
about 25 % of the requests within the TTFT / TPOT limits. (The Xid 31 crash above is therefore not what fails the
evaluation: all three evaluated runs had 0 errors. It stays a local shuffled-order problem, lower priority.)

| tag | config | score | organizers' summary |
|---|---|---|---|
| v0.11.0 | MTP off, 64 GiB store, PSI 2 | 0.0352 | time limit, ~2 % unfinished, accuracy ~100 %, SLO ~30 % |
| v0.12.0 | MTP on (context < 262144), 256 GiB store | 0.0443 | per-request accuracy 92 %; "not a load / resource problem" |
| v0.12.1 | MTP off, 256 GiB store, PSI 3 | 0.036 | SLO ~25 % |

- The store size made no difference, MTP made +23 %. v0.12.0's mail arrived 81 min after the push, so the run is at
  most ~70 min: N <= ~190 requests (not the 516 / 4 h assumed on 12-14).
- A model that fits all three: books are processed one after another (two long books do not fit the pool), each
  costs prefill P + summary decode D, and MTP halves D: (P + D) / (P + D/2) = 1.23 gives D = 0.38 of the total,
  e.g. 104 s + 63 s per 6-request book. The hidden load is heavier than the public sample (longer books and / or a
  higher rate) and we do not keep up; requests then queue past 10x TTFT.
- Local MTP-on soaks (c7 - c11, all 86 books, fixed 5 GiB pool, full context) against the MTP-off soak
  `c16b_all86_k3`: 0 - 0.4 % of the requests below 60 % of the reference score. MTP itself is not an accuracy risk;
  v0.12.0 lost its 8 % to the shortened context.
- TPOT: the client computes (done - first chunk) / (output tokens - 1). Vanilla vLLM 0.34 (`probe_vanilla_b71`,
  book 71, 68k tokens, local): the first two tokens arrive together, then one per 40 - 45 ms; TPOT 39 - 66 ms for
  every kind, stream closes 42 - 82 ms after the last token. Ours under load (`c16b_all86_k3`): blank answers
  (4 - 6 tokens) median 57 ms, p90 144 ms, max 222 ms; S2: median 104 ms, max 324 ms.
- Organizers' Q&A (asked 12-11, answered 12-12): sending the first N (e.g. 4 - 8) generated tokens as one SSE chunk
  is allowed. `aisc_patches/firstchunk.py` (`AISC_FIRST_CHUNK=8`): the first chunk waits for 8 tokens or the end of
  the request; an answer of <= 8 tokens then has TPOT ~ (stream close delay) / (n - 1).

cand31 = cand18 + `AISC_FIRST_CHUNK=8`. cand32 = cand31 + `AISC_MTP=auto` (MTP only when the full 262144 context
fits, else restart without it) + default `GPU_BUDGET_GIB` 23.6.

### cand32 validation, long books at the real rate (12-15, local)

Books 8, 40, 139, 2 (24 requests of 241k - 255k tokens), `TIME_SCALE=1`, Poisson 0.1 rps, book order.
MTP is emulated locally with `AISC_MTP=1 KV_CACHE_BYTES=4933287936` (246 blocks -> max context 256,768; the
local card has no room for the vLLM-sized MTP pool at 262144).

| run | image | errors / non-200 | duration | req/s | accuracy | TTFT mean / max (size-aware ratio max) | TPOT mean / max | server peak |
|---|---|---|---|---|---|---|---|---|
| `c32m_long4_k1` | cand32, MTP on, first chunk 8 | 0 / 0 | 901 s | 0.0266 | 0.8958 | 620 / 891 s (3.1) | 22 / 36 ms | 22,986 MiB |
| `c18_long4_k1` | cand18 = v0.12.1, MTP off | 0 / 0 | 1130 s | 0.0212 | 0.8950 | 762 / 1117 s (3.9) | 81 / 129 ms | 22,681 MiB |

- Duration ratio 1130 / 901 = 1.25, the evaluated ratio v0.12.0 / v0.12.1 is 0.0443 / 0.036 = 1.23: the hidden
  run behaves like serial long books, and MTP is worth the same there as here.
- First chunk: blank answers (4 - 5 tokens) leave in one chunk, TPOT 0.3 - 0.5 ms (MTP off: 56 - 129 ms).
  Next answers 23 - 36 ms (MTP off 64 - 102 ms), summaries 34 - 36 ms (54 - 58 ms).
- Summaries are longer with MTP (817 - 1034 tokens vs 698 - 1089), ROUGE per summary within +-0.03 of MTP off.

### 12-15 midday: will MTP get the full context on the evaluation card? (re-reading v0.10.0 / v0.12.0)

Facts checked today:

- An over-length prompt is answered with HTTP 400 (`BadRequestError`, "maximum context length is N tokens"; tested
  on the running cand32 server with a 300k-token prompt). The public client counts that as a request error. The
  v0.12.0 mail says "오류 없이 전 요청이 완료" and 8 % below the per-request floor, so "the long books were refused"
  (my diagnosis of 12-15 00:30) does not fit the mail unless the organizers' harness scores a 400 as an empty
  answer. Open: (A) context shorter than the longest prompts, or (B) something in the MTP path that only the
  evaluation run exercised.
- Local evidence against (B): same-prompt comparison of MTP-on runs with the MTP-off reference `c16b_all86_k3`
  (score < 0.6 x reference): `c11_all86_k3` 1 of 516, `c11_all86_k2.2` 1 of 516, `c11_all86_shuf_k3` 1 of 321,
  `c32m_long4_k1` 0 of 24; MTP-off `c16_all86_shuf_k3` 0 of 497. Next / blank answers are byte-identical to the
  MTP-off run in 98 %; summaries differ in every run (also MTP off vs MTP off), ratio p5 0.84 - 0.88.
  (The 3 - 7 % I first saw for the shuffled 40-book runs were different questions under the same request id.)
- Book lengths, 86 local books: requests above N tokens: 12.8 % (212000), 10.5 % (219776), 8.1 % (225000),
  7.0 % (230000), 4.7 % (236096 - 241000), 3.5 % (245000), 1.2 % (250000), 0 (256768).
- vLLM sizing of the extensible pool (`measure_kv_cache_bytes`): available = min(requested - non-KV used,
  free apart from the pool - max(1 GiB, 0.75 x transient)) - max(transient peak, torch reservation growth).
  Local 3090, MTP on: 5.84 GiB free after warm-up, non-KV 16.79 GiB (MTP off 15.77), kept for transients 0.89
  -> 212 blocks = 219776 tokens; the binding term is the physical one (free - 1 GiB), `GPU_BUDGET_GIB` does not
  matter here. It matters only where the card has more free memory than the budget.
- A request needs 10 pool blocks besides its tokens with MTP (212 blocks -> 202 x 1088 tokens); the full context
  needs 241 + 10 = 251 blocks = 4.69 GiB. v0.12.0 kept MTP, so it had >= 227 blocks (N >= 236096) on the
  evaluation card; if (A) holds it had < 251.
- cand32 (budget 23.6 instead of 23.2) adds 0.4 GiB = 21 blocks only if the evaluation card is budget-bound, and
  nothing if it is bound by free memory. Not enough to rely on.

**cand33** (image sha256:e26bc901...) = cand32 + a second MTP attempt in the entry point: if vLLM's own sizing gives
less than 262144 tokens, the trial's log ("Memory after warmup: X GiB free ...") tells what this card has; a fixed
pool is sized to leave 1.15 GiB of device memory free and to keep (held after warm-up + pool) <= 22.6 GiB; if it
holds the full context the server is started with `--kv-cache-memory-bytes` and kept once the API port answers,
otherwise (or if that server exits before it is ready, as v0.10.0's fixed 5.0 GiB pool did on the evaluation card)
the server starts without MTP. Local numbers: fixed pool 253 blocks (needs 252).

### 12-15 12:15 - 12:50: the v0.12.0 evaluation path under load (`v12auto_p20_shuf_k1`), cand32 default path

| run | image / path | errors | req/s | TTFT ratio max | TPOT mean / max | accuracy vs MTP-off reference |
|---|---|---|---|---|---|---|
| `c32_S2_k1.5` | cand32, default path (local: MTP off), first chunk 8 | 0 (non-200: my own over-length probe) | 0.0598 | 5.2 | 59 / 176 ms (cand18: 324 ms max; blank answers 0.2 - 0.4 ms) | - |
| `v12auto_p20_shuf_k1` | pushed v0.12.0 image, `AISC_MTP_TRY_GIB=0 AISC_MIN_MODEL_LEN=200000`: MTP kept, pool sized by vLLM (217 blocks, max-model-len 225216), first 20 of the 86 books, shuffled, real rate | **18** (books 2, 8, 30: HTTP 400, the client records `RuntimeError: HTTP 400`) | 0.0522 (102 ok / 1955 s) | 8.3 | 51 / 310 ms | 102 same-prompt requests: 84 identical outputs, **1 below 0.6 x reference** (`en_sum_next/26/1`, answer B instead of D); means: summaries 0.340 / 0.342, next 0.911 / 0.928, blank 0.971 / 0.971 |

- The path v0.12.0 took on the evaluation card (MTP auto kept, extensible pool, shortened context) is accurate for
  every request that fits and refuses the rest with HTTP 400. With the public client those are request errors, not
  low scores. So either the organizers' harness reports a 400 as a failed-accuracy request ("오류 없이" in the mail
  then only means no transport errors / timeouts), or the 8 % have a cause that no local run shows. Nothing local
  supports the second reading (MTP-on answers below 0.6 x reference: 2 of ~1200 short answers, 1 of ~190
  summaries over all MTP-on runs on record).
- Result mail timing: v0.12.0 was pushed 23:04 and the mail came 00:25, so pull + start + run took <= 81 min and
  the run has at most ~200 requests (0.0443 req/s x 75 min); v0.11.0's "time limit, 2 % unfinished" at
  0.0352 req/s then gives a limit of 60 - 90 min (N ~ 130 - 195). The 516-request / 4 h picture of 12-14 is wrong.

### 12-15 12:52 - 13:16: cand33 entry point, all three start-up paths (local, `AISC_MTP_TRY_GIB=0`)

| run | path taken | start-up | result |
|---|---|---|---|
| `c33_step3_start` (fixed pool forced to 420 blocks) | trial N = 225216 -> fixed pool: `CUDA out of memory` at the KV allocation, 32 s after its start -> MTP off, 262144, 1.23x | **278 s** | ready |
| `c33_step2_long4_k1` (books 8, 40, 139, 2, real rate) | trial N = 225216 (217 blocks; 5.96 GiB free apart from the pool, 16.77 GiB held) -> fixed pool 257 blocks -> MTP on, 262144, 1.03x | 237 s | 0 errors / 0 non-200, 845 s (cand32 emulation with 246 blocks 901 s, MTP off 1130 s), 0.0284 req/s, accuracy 0.8911, TTFT ratio max 2.8, TPOT 23 / 56 ms, no request below 0.6 x MTP-off, server peak 23160 MiB |

- A fixed pool that does not fit fails immediately when the KV tensor is allocated (this is what v0.10.0 hit on
  the evaluation card on 12-11: "KV cache larger than the free GPU memory"), so the third step costs ~40 s more.
- GPU memory growth after "ready" in recent runs: 420 - 680 MiB; over the emptied state after warm-up the fixed
  246-block run grew by ~1.1 GiB (torch keeps what it once reserved), cand7 - 11 ran with 0.9 GiB of room.
  -> **cand34** (sha256:01f3c585...): the second attempt takes only the blocks the full context needs
  (241 + 10 + 2 spare = 253) when they leave >= 1.15 GiB free, instead of as many as fit; everything else stays
  free for transients. Queue `val_c34.sh` (all with `AISC_MTP_TRY_GIB=0`): `c34_p20_shuf_k1` (same scenario as
  `v12auto_p20_shuf_k1`, now with the full context), `c34_shuf40_k4` (the scenario in which cand18 hit Xid 31 after
  18 min), `c34_all86_k3` (book order, same prompts as `c16b_all86_k3`).
- `c33_step2_S2_k1.5` (second-attempt path, MTP on, 262144, 257 blocks): 0 errors / 0 non-200, 0.0637 req/s
  (`c32_S2_k1.5` with MTP off: 0.0598), TTFT ratio max 5.4 (5.2), TPOT 33 / 120 ms (59 / 176 ms), accuracy 0.8511
  (0.8525), no request below 0.6 x the MTP-off run, server peak 23164 MiB.

### 12-15 13:40 - 14:25: `c34_p20_shuf_k1` (cand34, forced MTP path, full context, shuffled 20 books, real rate)

Start-up 237 s (trial 217 blocks -> fixed pool 253 blocks, 262144, 1.01x). 120 of 120 requests, 0 errors / 0 non-200,
2596 s, 0.0462 req/s (the v0.12.0 path with three books refused: 102 in 1955 s), TTFT p50 / p90 / max 383 / 1690 /
2129 s (size-aware ratio max 8.4, 6 above 8 x), TPOT 24 / 192 ms. Same prompts as `c16b_all86_k3`: 100 identical
outputs, **0 below 0.6 x reference**; means summaries 0.331 / 0.339, next 0.922 / 0.922, blank 0.976 / 0.976.
Server peak 23344 MiB = 1.3 GiB above (held + pool): with a fixed pool torch's allocator has no cap and grows
until the card is full (about 0.2 GiB was left free here).

-> **cand35** (sha256:6512bab7...): the second attempt has two variants. (a) If the trial was limited by the budget
and not by the card (free apart from the pool - 1 GiB - kept >= pool), vLLM sizes the pool again with the trial's
budget + the missing blocks + 0.05 GiB (at most 23.3 GiB), so its own allocator cap applies and the process cannot
grow towards the 24 GiB limit on a card with spare memory. (b) Otherwise the fixed pool as in cand34.

### 12-15 14:26 - 16:45: c34_shuf40_k4 (the scenario in which cand18 died of Xid 31)

cand34, forced MTP path (fixed pool of 253 blocks, max-model-len 262144), 40 shuffled books, k=4, 240 requests.

| run | requests | errors | non-200 | duration | TTFT ratio max | TPOT mean/max | server peak | startup |
|---|---|---|---|---|---|---|---|---|
| c34_shuf40_k4 | 240/240 | 0 | 0 | 8188 s | 8.0 (none above 8) | 18 / 181 ms | 23,353 MiB | 242 s |

- No crash, no Traceback, no Xid in 2.3 h. cand18 (MTP off) died twice in this scenario at about 18 min, so this is not
  evidence that the Xid 31 cause is gone, only that this path survived the same load once.
- Accuracy against MTP-off references with the same gold and input length (45 requests match, mostly summaries):
  1 below 0.6x, `en_sum/54/0` (0.0932 vs 0.3616, 234,391 tokens, 1200 output tokens, self-correction loop about the title).
- That request across all past runs: MTP off (c13, c15, c16b) 3 of 3 good, starting with "**Summary of Ivanhoe**";
  MTP on 12 of 17 looping (c7, c9, c10, c11, c34 ...), 5 of 17 good (c8_all86, c8cap, edf_seg, base_seg, shuf40_c12d).
  The first output token already differs ("Set" vs "**"), so the split happens in the prefill numerics, not in the
  speculative step. Same class as the book 48 loop noted on 12-08: a near-tie prompt whose outcome is fixed per
  (image, scenario). Against a clean baseline output it is one request below the 60 % floor (1 of 516 in the 86-book set).
  Not fixable without changing outputs; stated as a known risk in the submission decision.

### 12-15 16:48 - 17:02: cand35 start-up paths

| run | override | trial | second attempt | result | startup |
|---|---|---|---|---|---|
| c35_stepA_start | `AISC_MTP_TRY_GIB=0 GPU_BUDGET_GIB=21.0 AISC_MIN_MODEL_LEN=200000` | 155 blocks, 157,760 | (a) budget 20.5 -> 21.316 GiB, 198 blocks (196 needed) | MTP on, 204,544 | 237 s |
| c35_stepB_start | `AISC_MTP_TRY_GIB=0` | 217 blocks, 225,216 | (b) fixed pool 253 blocks (5,073,666,048 B) | MTP on, 262,144 | 237 s |
| c35_default_start | none | not tried (usable 22.234 < 22.4) | - | MTP off, 262,144, 305 blocks | 181 s |

The budget branch behaves as computed: the raised budget gives exactly the missing blocks plus two.

### 12-15 evening: Q&A re-read, and what an engine crash looks like to the evaluation client

Q&A (33 comments, read 18:10): first-N-token buffering allowed (12-12); `--language-model-only` allowed, hidden eval
is text only (12-14); a time-limit failure stops the run before SLO is judged (12-14); no further detail on the
environment. Another team's failure mail quoted the organizers' guide "--gpu-memory-utilization ... A100-40GB 기준
상한 0.60" -> the container probably sees the whole 40 GB card and the 24 GiB limit is checked by measurement, so
pool sizing on the evaluation card is bound by our budget, and v0.12.0 (budget 23.2) may have had the full context.

Numbers from the three mails: 0.0352 with ~2 % unfinished (v0.11.0) and 0.036 with all finished (v0.12.1) give
N/T = 0.0359, so v0.12.1 ended almost exactly at the limit; v0.12.0's mail came 81 min after the push ->
T = about 90 min, N = about 190.

The 86-book soak of cand35 was stopped by hand at 215/516 (0 errors, no crash, 1.5 h) to run this first.

`c18_p20_shuf_k1` (v0.12.1 image, 20 shuffled books, real rate): **engine crash after 19 min**
(CUBLAS_STATUS_EXECUTION_FAILED / illegal memory access, the Xid 31 family, fourth scenario-deterministic hit for
the MTP-off engine). What the public client recorded:

| requests | client errors | empty outputs (score 0) | reported accuracy |
|---|---|---|---|
| 120 | **0** | **58** (all requests in flight at the crash) | 0.4352 |

A request whose stream ends after the HTTP 200 line has `error = None` and an empty output. So an engine crash
after the last arrival is reported as "no errors, all requests completed, N % below the per-request floor" - the
exact wording of the v0.12.0 mail (8 %). Three explanations of that mail are now on the table:
(A) long books refused with HTTP 400 - the public client counts those as errors, which the mail excludes;
(B) MTP-path accuracy loss seen only on the evaluation card - no local support (1 of 516);
(C) **engine crash late in the run** - fits the mail word for word, and the crash is reproducible here.
(C) makes the crash the first thing to fix. Known to avoid it: `CUDA_LAUNCH_BLOCKING=1` (98 min) and
`AISC_COW_DIAG=phase` (synchronize around steps that copy state blocks; 47 min where the crash was deterministic
at 18 min). Test running: `c35off_phase_p20_shuf_k1` (cand35 default path + `AISC_COW_DIAG=phase`, same scenario).

Short answers and TPOT: the blank answers (4-5 tokens, one third of the requests) had TPOT p50 44 ms / max 310 ms in
the v0.12.0 image and p50 141 ms / max 324 ms in the v0.12.1 image (before its crash); with the 8-token first chunk
(cand32+) they are 0.2-0.4 ms. If the baseline's value for such answers is small (unanswered Q&A question of
12-02), this alone explains a large part of the 25-30 % SLO pass rate of the MTP-off submissions; none of the
evaluated images had the first-chunk buffering.

### 12-15 19:08 - 19:55: crash mitigation on the crashing scenario, and cand36

`c35off_phase_p20_shuf_k1`: cand35 default path (MTP off, the engine configuration of v0.12.1 plus first chunk) with
`-e AISC_COW_DIAG=phase`, the scenario in which cand18 had died after 19 min one hour earlier.

| run | requests | errors | empty outputs | duration | req/s | TTFT ratio p50 / max | TPOT sum / next / blank p50 | peak |
|---|---|---|---|---|---|---|---|---|
| c18_p20_shuf_k1 (no sync) | 120 | 0 | 58 (crash at 19 min) | - | - | - | 67 / 90 / 141 ms | - |
| c35off_phase_p20_shuf_k1 | 120 | 0 | 0 | 2793 s | 0.0430 | 4.0 / 9.1 | 57 / 60 / 0.3 ms | 22,366 MiB |
| c34_p20_shuf_k1 (MTP on, fixed pool) | 120 | 0 | 0 | 2596 s | 0.0462 | 3.7 / 8.4 | 35 / 32 / 0.2 ms | 23,344 MiB |

- No crash: 172 synchronized copy steps in 47 min. Second scenario in which the synchronization removes a
  scenario-deterministic crash (d13 was the first). Outputs: 99 of 120 identical to the MTP-on run, none below 0.6x.
- MTP gain on this workload is only 7.6 % in duration (2793 vs 2596 s); the evaluation ratio v0.12.0 / v0.12.1 is
  1.23. With the long books refused the local ratio would be 2793 / 1955 = 1.43, with everything served 1.08; a run
  cut short by a crash with 8 % of the requests still in flight lands in between. This favours (C) again.
- SLO calibration (TTFT / size-aware solo estimate on the 3090; pass share if the real threshold is 1/s of 10 x
  that estimate): MTP off s=1 100 %, s=2 58 %, s=4 43 %, s=8 23 %; MTP on s=2 60 %, s=4 37 %, s=8 22 %.
  The 25 % of v0.12.1 needs s = 4-8 if this scenario resembled the hidden one. So neither engine is predicted to
  pass the SLO on TTFT; MTP changes TPOT (halved) much more than TTFT.
- Likely shape of the hidden workload (inference): about 190 requests in a 90-min limit at 23-28 s per request on the
  A100, which is 2-3 x the cost per request of the sample mix on a faster card -> fewer requests per book than the
  sample's six (for example two per book over ~90 books). The sample file itself says the real evaluation does
  not use these multiple-choice questions as they are.

cand36 (sha256:45c72b22…) = cand35 + `AISC_COPY_SYNC_DEFAULT=phase` (image default `AISC_COW_DIAG=phase`).
Queue `val_c36.sh` -> results/val_c36.log: c36_p20_shuf_k1 (forced MTP path), c36_default_start,
c36off_shuf40_k4 (MTP off, the scenario of the first three crashes), c36_all86_k3 (forced MTP path).

### 12-15 19:57 - 20:50: cand36, forced MTP path on the shuffled 20-book run

| run | requests | errors | empty outputs | duration | req/s | TTFT ratio max | TPOT mean / max | synchronized steps |
|---|---|---|---|---|---|---|---|---|
| c36_p20_shuf_k1 | 120 | 0 | 0 | 2583 s | 0.0465 | 8.4 | 25 / 185 ms | 215 |

Same speed as cand34 without the synchronization (2596 s), so the mitigation costs nothing measurable.
`c36_default_start`: default path starts with MTP off and the patch enabled, 182 s.

### 12-15 22:00: cand37 = cand36 with the memory budget of the evaluated images

cand37 (sha256:d1c9ba20…): `GPU_BUDGET_GIB` default 23.6 -> 23.2, `AISC_MTP_REQ_MAX_GIB` 23.3 -> 23.0. Reason: if the
evaluation container sees the whole 40 GB card (organizers' guide text "A100-40GB 기준 상한 0.60"), the budget binds
there; 23.6 leaves 0.4 GiB under the 24 GiB limit for the 0.48 GiB spike seen on 12-14, while 23.2 ran v0.12.0 and
v0.12.1 without a memory failure and still gives about 269 MTP blocks (253 needed). No effect on the 3090.
Queue `val_c37.sh` -> results/val_c37.log (after c36off_shuf40_k4): start-up paths A / B / default,
`c37_h2_shuf_k2` (86 books, two requests per book, shuffled, k=2: the inferred shape of the hidden workload),
`c37_all86_k3`.

### 12-15 20:53 - 23:10: c36off_shuf40_k4 (MTP-off path with the synchronization, the scenario of the first crashes)

| run | requests | errors | empty outputs | duration | TTFT ratio max | TPOT mean / max | synchronized steps | peak |
|---|---|---|---|---|---|---|---|---|
| c36off_shuf40_k4 | 240/240 | 0 | 0 | 8202 s | 9.3 | 40 / 454 ms | 440 | 23,289 MiB |

cand18 (same engine configuration without the synchronization) died in this scenario after 17, 39 and 46 min; this
ran 2.3 h. 203 of 240 outputs identical to the MTP-on run of the same scenario, none below 0.6x.
With c35off_phase_p20_shuf_k1 and c36_p20_shuf_k1 the mitigation has now covered both engine paths.
TPOT max 454 ms without MTP (181 ms with MTP in c34_shuf40_k4): the MTP-off path is the weaker one for TPOT.
(A c36_all86_k3 run started by mistake after it - a 5 s poll lost the race against the queue's stop check - and was
stopped after 19 min; `c37_stepA_start` then failed on the container name and is re-queued in val_c37a.sh.)

### 12-16 00:00 - : ours vs plain vLLM settings on other workload shapes

Question: is there a workload shape on which our scheduling / offload stack is slower than a plain server? Every
validation so far used the sample's shape (100k-250k-token books, six requests per book).
`scripts/bench_scaled.py` got `TRUNC_CHARS=n` (first n characters of every book).
Arms: **ours** = cand37, forced MTP path. **plain** = cand37 with every AISC patch off except the host-resident
embedding table, server arguments `--language-model-only --kv-cache-dtype fp8 --max-model-len 262144
--max-num-batched-tokens 2176 --max-num-seqs 16 --max-cudagraph-capture-size 32` (the stock batching defaults did
not become ready within 15 min on the 3090: plain_start_A), no host offload, no MTP.
Local GPU clock during these runs: 450-1050 MHz of 2115 (SW thermal slowdown), so only the ratio between arms counts.

| shape | arm | requests | errors | duration | req/s | TTFT p50 / p90 / max | TPOT sum p50 / next p50 |
|---|---|---|---|---|---|---|---|
| S2: 86 excerpts of ~30k tokens, 2 requests each, 0.3 req/s, shuffled | ours | 172 | 0 | 1598 s | 0.1077 | 769 / 1032 / 1109 s | 89 / 53 ms |
| | plain | 172 | 0 | 2516 s | 0.0684 | 929 / 1773 / 2005 s | 250 / 431 ms |

S2: ours is 1.57x faster and has a third of the TPOT; no pathology on medium prompts. (S1, 4k-token prompts, failed
in the client's question generator for both arms and is re-queued without fill-in-the-blank questions.)
cand37 start-up: path B (fixed pool 253 blocks, MTP on, 262144) 238 s; default path (MTP off) 182 s.

## v0.13.0 = cand37, submitted 2026-12-16 01:54 KST

Image `sha256:d1c9ba20…` pushed as `v0.13.0` (manifest `sha256:a4f22c9b…`, single platform, docker v2).
Differences from the evaluated images (v0.12.0 MTP on / v0.12.1 MTP off):

| change | why |
|---|---|
| device synchronised around engine steps that copy recurrent-state blocks (`AISC_COW_DIAG=phase`) | the engine crash of the shuffled runs (17–46 min without it, none in 43–137 min with it, both MTP paths); to the evaluation client such a crash is "0 errors, empty outputs" = the v0.12.0 verdict |
| first 8 generated tokens sent as one chunk (`AISC_FIRST_CHUNK=8`) | 4–5-token answers had a TPOT of 44–141 ms (0.2–0.4 ms now); allowed in the Q&A of 12-12 |
| MTP auto with a second sizing attempt (budget-bound card: resize; free-memory-bound card: fixed 253-block pool) | MTP on wherever the full 262,144-token context fits; else MTP off |
| budget 23.2 GiB, second attempt at most 23.0 GiB | the value v0.12.0 / v0.12.1 ran with, without a memory failure |

Pre-submission check of the second-attempt decision (code extracted from the image, fake trial logs): 40 GB card
with a 240-block trial → `sized 0.5821 22.993`; 251 blocks → `sized 0.5769 22.787`; 215 blocks → no second attempt
(23.46 GiB needed, MTP off); 3090 → `fixed 5073666048`. Image entrypoint identical to the repo file.

Expectation: the crash and the short-answer TPOT are fixed; whether TTFT meets the SLO is not predicted by any
local calibration (the thresholds and the hidden load are unknown).

## 2026-12-16 02:00 - 03:40: why the evaluated runs fail the SLO; windowed prefill attention (rejected as tested)

**Decomposition of the evaluated runs** (inference). v0.12.1 (MTP off) 0.036 req/s and v0.12.0 (MTP on) 0.0443 req/s
at N ≈ 190 give 5300 s and 4300 s. MTP changes only the number of decode steps (1.74 tokens per step), so the
decode-only steps cost about 2350 s without MTP and 1350 s with it, and everything else about 2950 s. The local
run of the same shape agrees with the expected hardware ratios: `shape_s3_ours` (cand37 forced MTP, 30 books x
[1 summary + 1 next], shuffled, 0.1 req/s) took 3870 s = 129 s per book (about 106 s prefill + 23 s decode-only),
against 45 s per book in the evaluation if it has ~95 books (31 s + 14 s: prefill 3.4 x, decode 1.6 x faster).
In that local run only 52 % of the requests are within 10 x the size-aware solo estimate.

`scratchpad/sim_eval.py` (single server, earliest deadline first, 95 books x 2 requests, thresholds = 10 x theta x
our prefill time): the 25 % of v0.12.1 corresponds to theta 1.3 - 2; at that calibration the MTP-on run passes
37 - 44 % of the requests, and every request passes only with prefill / 1.7 - 2 and decode-only time / 2.5 - 4.

**Second reading, not excluded:** v0.12.0's mail named only the accuracy failure and said "rather than a load /
resource problem". If the arrival rate is ~0.045 req/s instead of 0.1 (190 requests over ~4200 s), the MTP-on run
keeps up (lag < 100 s) and passes the SLO, while the MTP-off run falls behind by 0.26 s per second and passes its
first ~25 % — the same numbers. The v0.13.0 result (MTP on, crash fixed) separates the two readings.

**Windowed prefill attention** (`AISC_ATTN_WIN`, `attn_seg.py`): a prefill chunk that ends >= 4096 tokens before
the end of its prompt attends to the first 1024 tokens and the 16384 tokens before it; all K/V stored; question
tail and decode dense. Rules: attention backends and KV management are allowed subject to the accuracy criteria,
and the organizers did not prohibit another team's block-sparse prefill question (12-04 / 12-07).

| run | duration | req/s | TTFT mean / max | TTFT ratio > 10 x | mean score (ratio to exact) | below 0.6 x exact |
|---|---|---|---|---|---|---|
| `shape_s3_ours` (exact) | 3870 s | 0.0155 | 1246 / 3458 s | 29 of 60 | 0.6425 | - |
| `shape_s3_win16` | 2849 s | 0.0211 | 925 / 2436 s | 6 of 60 | 0.6367 (0.991; summaries 0.955) | **3 of 60** |

- 29 % of the context tokens attended, prefill about 1.47 x faster, the run 1.36 x.
- Accuracy: two summaries fall into a repetition loop (`en_sum/19/0` 0.057 vs 0.315, `en_sum/40/0` 0.166 vs 0.388)
  and one next-question flips (`en_sum_next/8/0`, 255k tokens). 5 % of the requests below the per-request floor:
  **not usable as tested.** A wider window gives less (about 1.2 x at 30k) for an unknown remainder of the risk.
- `AISC_SCHED_TIME=1`: Scheduler.schedule() costs 0.5 - 0.9 ms per step with 4 - 35 requests waiting, i.e. about
  1 % of a 60 ms decode step: the scheduling patches are not a CPU bottleneck.
- Step count of that run: 14000 steps, about 11450 of them decode-only (one summary decoding, c ≈ 1.1) = ~690 s.
  Decode-only time shrinks only with tokens per step or summaries per step, not with mixing (12-07/08 result).

Next: MTP draft length 2 and 3 on the same scenario (`shape_s3_k2`, `shape_s3_k3`; `AISC_MTP_K` in the entrypoint).

**`shape_s3_k2` (03:30 - 04:40) did not test draft length 2.** With `AISC_MTP_K=2` the MTP trial gives 205 blocks
for 208,896 tokens (13 blocks besides the tokens, 10 at K = 1; held 16.97 GiB against 16.78), the full context needs
256 blocks = 4.78 GiB, the local card allows 4.59 → the entrypoint started without MTP. So the run is the MTP-off
arm of the scenario: 4074 s against 3870 s with MTP (5 % here, 23 % in the evaluation, where prefill is ~3.4 x
faster and decode only ~1.6 x), answers 29 of 29 identical, and **2 client timeouts** (both requests of the
255k-token book waited past 3600 s; a local overload artefact, the same book got its first token after 3458 s in
the MTP-on run). Draft length 2 on the evaluation card would need 256 of the ~260 - 269 blocks expected there:
too close to plan on. `shape_s3_k3` cancelled.

**`shape_s3_win32` (04:43 - 05:37): window 30000.** 3042 s (1.27 x the exact run), 44.8 % of the context tokens
attended, mean score ratio 0.991 (summaries 0.954), and again 3 of 60 below 0.6 x the exact score: `en_sum/19/0`
loops as with 16k (0.060 vs 0.315), `en_sum/14/0` loops (0.083 vs 0.429), `en_sum_next/8/0` flips as with 16k.
**Windowed prefill attention is rejected**: both sizes break the per-request floor on ~5 % of the requests, and a
wider window has almost no gain left. The code stays in `attn_seg.py`, default off (`AISC_ATTN_WIN=0`).

## 2026-12-16 05:42 - 08:29: local emulation of the evaluated run shape with cand37 (`c37_h2_emul_k2.9`)

cand37 (= v0.13.0) with MTP forced on, 86 books x [1 summary + 1 next], shuffled, arrival times stretched by 2.9
(`TIME_SCALE=2.9`, the measured local / eval time ratio per book), `AISC_EDF_CAP=7830`, client timeout 10440 s.

- 172 / 172 requests, 0 errors, no non-200, 9798 s (0.0176 req/s; 0.0509 req/s in eval time), accuracy 0.6448,
  TTFT mean / max 2897 / 6574 s, TPOT mean / max 51 / 191 ms (worst 3.4x solo), server peak 23,284 MiB.
- Share of requests with TTFT <= X x the local solo estimate: 3x 7.0 %, 4x 8.1 %, 5x 12.8 %, 6x 15.1 %, 8x 18.0 %,
  10x 20.3 %, 13x 25.6 %, 15x 26.2 %, 20x 37.2 %.
- Reading: if the hidden arrival rate is 0.1 req/s, v0.13.0 passes the TTFT SLO for about 20 - 37 % of the requests
  (threshold slack 1 - 2x), at the lower end of the queue simulator's 37 - 44 %. Under the slower-arrival reading the
  emulation says nothing (the scale factor assumes the 0.1 req/s reading). The v0.13.0 mail decides.

## 2026-12-16 08:20: mixed steps (`AISC_MIX`, `aisc_patches/mixstep.py`, default off), dev39

Idea: a decode step reads the weights once whatever its batch is; with the shipped cadence (2176-token chunk on every
2nd step) a summary gets ~2 decode steps per ~2 s while the next book prefills, so most of its ~500 steps run later
as decode-only steps (local s3 shape: 11,450 of 14,000 steps; evaluated runs: ~1350 s of 4300 s with MTP). With
`AISC_MIX=N`, while any running request decodes, every step carries a prefill chunk of N tokens per decoder (no
prefill interval), so decode steps ride on prefill work. 12-07/08 "mixing does not help" was measured with 2176-token
chunks only; the sub-block cap of the very first runs (`v2_cap512_s3`, 2.3 s per step) was never root-caused.
Expected: attention of a 272-token chunk costs ~15 % more per token than the BF16 path at 2176 (it uses the stock FP8
kernel below `AISC_ATTN_MIN_Q`), i.e. ~8 % of the prefill; the decode-only time saved is 18 % locally and up to 31 %
on the eval card. Queue: `mix_b8_base`, `mix_b8_m272`, `mix_b8_m544` (books 1,3,4,7,12,18,19,5 x [summary + next],
shuffled, 0.1 req/s, forced MTP, per-class step times logged by the patch).

## 2026-12-16 09:03: v0.13.0 result mail — evaluation failed on the latency SLO only

Mail (09:03 KST): status failed, 0.0415 req/s. "All requests completed without errors, the per-request and the mean
accuracy criteria both passed, but only about 54 % of the requests passed the latency SLO (first-token delay)."
First evaluated run with no error and both accuracy criteria met.

- Rate: 0.0415 req/s (v0.12.0 with MTP: 0.0443, v0.12.1 without: 0.036) -> MTP was on at the eval card; ~6 % below
  v0.12.0, the likely price of the device syncs around the state-copy steps. With N ≈ 190 the run took ≈ 4580 s.
- Reading B ("arrival ≈ 0.045 req/s, MTP on keeps up") is dead: the server was capacity-bound and 46 % failed.
- Calibration of the threshold slack: the queue simulator (`sim_eval.py`, P 3228 s + D 1350 s) gives 54 % at
  theta ≈ 2.8 - 2.9 (10 x baseline solo TTFT ≈ 28 x our own solo prefill time), not 1.3 - 2 as fitted on v0.12.1's
  25 % (that run probably also lost short answers on TPOT, fixed since by the first-chunk buffering). The local
  emulation reaches 54 % at 26.9 x the local solo estimate, the same slack.
- What a full pass needs at theta 2.8 (simulator, shuffle / book-shuffle order): decode-only time / 2 (W 3940 s):
  73 - 85 %; decode-only time gone (W 3280 s): 95 - 100 %; prefill / 1.2 + decode-only / 3 (W 3180 s): 97 - 100 %.
  Target: total work ≲ 3200 s, i.e. ~1.4 x the present capacity (was believed to be 1.7 - 2 x).
- Consequence: the decode-only time (≈ 1350 s of 4580 s) is the whole gap. Mixed steps (`AISC_MIX`) are the
  direct attack; first run `mix_b8_m272_v1` was 51 % slower than the baseline (988 s vs 655 s) because the tokens a
  small chunk leaves over in the step budget admitted more cold books (1.41 M tokens prefilled instead of 0.87 M,
  prefix cache hit rate 50 % -> 13 %). Fixed by setting the step budget to decoders' tokens + one chunk; rerunning.

## 2026-12-16 09:20 - 10:55: mixed steps measured — no gain on the local card (not adopted)

Books 1,3,4,7,12,18,19,5 x [summary + next], shuffled, 0.1 req/s, forced MTP, dev39.

| run | duration | mix steps (ms/step, tokens/step) | decode-only steps logged | prefix hit rate | next answers identical to base |
|---|---|---|---|---|---|
| `mix_b8_base` (shipped cadence) | 655 s | - | 2420 | 49.9 % | - |
| `mix_b8_m272_v1` (bug: full step budget) | 988 s | 1318 (360, ~590) | 1380 | 13.2 % | 7 / 8 |
| `mix_b8_m272_v2` (bug: chunk 0, 1 token per step) | stopped after 57 min | - | - | - | - |
| `mix_b8_m272` | 693 s (+6 %) | 1730 (205, 272) | 1144 | 49.9 % | 8 / 8 |
| `mix_b8_m544` | 635 s (-3 %) | 920 (347, 540) | 1034 | 49.9 % | 7 / 8 |

- Bugs on the way: (v1) the tokens a small chunk leaves in the step budget admitted more cold books (four prefills
  side by side, 1.41 M tokens prefilled instead of 0.87 M); fixed by a step budget of decoders' tokens + one chunk.
  (v2) `_mamba_block_aligned_split` was asked before the chunk limit was set and returned 0 for a chunk inside a
  block, so the prefill advanced one token per step.
- Result: prefill in 272-token mixed steps costs 0.75 ms per token against 0.60 at 2176 (+25 %), in 544-token steps
  0.65 (+8 %); that eats what the ~1300 saved decode-only steps (56 ms each) give. Per ride the gain is ~15 ms (272)
  to ~29 ms (544) of a 56 ms decode step: the decoder's own attention over its 120k context, the MTP head and the LM
  head are not shared, and the small chunk loses the BF16 attention path (< `AISC_ATTN_MIN_Q`). Same conclusion as
  12-07/08 from the other side: mixing moves decode steps, it does not make the step cheaper.
- `en_sum_next/7/0` flipped to the same different answer (16 tokens, score 0.1 instead of 1.0) in v1 and in m544 but
  not in m272: an exact change of chunk boundaries changes the BF16 numerics and re-rolls near-ties. v0.13.0's chunk
  boundaries are the ones known to pass both accuracy criteria at the evaluation; any change of chunking puts that at
  risk again. Reason enough not to ship a chunking change for a gain inside the noise.
- Also re-read from 12-08: backfilling / pairing by admission order is dead (a fitting cold book exists in <= 1.5 %
  of the blocked steps). Pair statistics for the 86 books: a random pair fits a 253 / 260 / 269-block pool in
  50 / 54 / 58 % of the cases, a triple in 4 - 8 %.

Simulator note: a slower-arrival model (0.045 - 0.06 req/s, theta 1 - 1.5) fits the 54 % as well as (0.1 req/s,
theta 2.8); v0.12.1's 25 % cannot discriminate (that run also lost short answers on TPOT). In every model that fits,
a full pass needs total work of about 3200 - 3800 s against 4580 s now, i.e. 1.2 - 1.4 x.

Next: `dec_ctx_probe` (solo summaries of books 18, 5, 8 = 83k / 145k / 255k tokens): decode step time against
context length, to see how much of a decode step is the attention over the long FP8 context (a kernel that could be
made cheaper) and how much is the weight read (which cannot).

## 2026-12-16 11:00 - 11:30: what a decode step is made of; exact options left (none that closes the gap)

`dec_ctx_probe` (dev39, forced MTP, solo summaries, decode-only steps with one request, local 3090):
context 255k tokens: 51.8 - 55.7 ms per step; context 145k: 48.4 - 50.8 ms. Slope ≈ 0.035 ms per 1k context tokens,
so ~44 ms of a ~52 ms step do not depend on the context: the step is the weight read (15.5 GiB main layers + the LM
head twice with MTP), not the attention over the long FP8 context (4 - 8 ms). A cheaper decode attention kernel
would save <= 10 - 15 % of the decode-only time. Not worth a kernel.

Natural noise of the per-request accuracy floor (all ordered pairs of 19 exact runs on the same prompts):
summary below 0.6 x the other run in 0.81 % of 12,556 pairs, next-sentence in 0.31 % of 22,034, blank 0 %.
Windowed attention against the same exact runs: summaries 9.7 % (16k) / 6.4 % (30k), next 2.2 %. The window is
8 - 12 x the natural rate -> rejected for good. (Natural rate x 95 + 95 requests ≈ 1 expected event per evaluated
run against a reference with different numerics; v0.13.0 passed both criteria at the evaluation.)

CPU-side decode (README: "CPU offload (weights, KV cache to host memory) is allowed") checked as the only idea that
would take the decode-only time off the GPU: fp32 matmuls over 8 layers' worth of weights with PyTorch on the local
Xeon Silver 4416+ (20 cores): 322 - 333 ms per 32-layer step at batch 1 (84 GB/s), worse per step at batch 2 - 8.
A summary needs ~500 steps (with MTP) -> > 150 s per summary against one arriving every ~34 s, and batching does not
come for free on the CPU. Dead even with a 2 - 3 x better hand-written kernel on the EPYC 7543 (untestable here).

Where the exact options stand after today (evaluated run: P ≈ 3230 s prefill, D ≈ 1350 s decode-only, target total
<= 3200 - 3800 s):
- mixed steps: -3 % ... +6 % locally (above); MTP draft 2: step +5 ms for 1.74 -> 2.18 tokens, ≈ -12 % of D = -3.6 %
  of the run, needs 256 pool blocks; decode attention kernel: <= -4 %; pairing by admission order: dead (12-08);
- decode concurrency is bound by the pool (253 - 269 blocks = 2.0 - 2.2 average books): even perfect pairing (with
  parking of decoders in the host store) ends at D / 2.2 -> ~3840 s, the edge of the target, for a large and risky
  scheduler change; prefill is FLOP-bound.
Conclusion: no exact change known to me reaches the target; an all-pass by 12-20 is unlikely.

**Correction to `dec_ctx_probe` (11:30).** Third book (18, 83k tokens): 33.1 - 35.3 ms per decode-only step, against
48 - 51 ms (145k) and 52 - 56 ms (255k). That is not a context effect: the card's SM clock was 735 - 1350 MHz at
64 - 70 °C after the 152 s / 72 s prefills and 1785 MHz after the 29 s one, so the probe mostly measured the thermal
throttle (a longer prefill leaves a hotter card). The context share of a decode step is therefore taken from the
attention microbenchmark instead (2176 queries over 133k FP8 context: 98 ms per layer = 0.045 ms per query token and
layer -> ~1 ms for two query tokens and nine layers, a few ms at most with the decode kernel's lower efficiency).
Conclusion unchanged: a decode step is the weight read; unthrottled it takes ~33 ms on this card.
Solo cold TTFT in this run: 152 s (255k), 72 s (145k), 29 s (83k).

## 2026-12-16 12:40 - 12:55: decode rows with CPU attention over the host copy of the context (idea + kernel microbenchmark)

Hourly check: Q&A 35 comments (new: team 범용성 asks what happens to a team's other valid submissions if its best one
fails the final reproduction; no organizer reply to it or to the token-pruning question), leaderboard unchanged
(last-modified 12-16 07:29 KST, ten teams, YunS absent).

**Idea.** A request that has finished its prompt only needs, per step, (a) the weight products for its 2 - 3 new
rows, which the GPU does for all decoding requests in one weight read, and (b) attention of those rows over its
context in the 8 attention layers + the MTP head. (b) is what pins its ~125 pool blocks (2.5 GB for a 136k-token
book) and thereby blocks the next cold book ("decode-only steps while a book waits", D ≈ 1350 s of the evaluated
4580 s). The context is already in the host store (FP8, `/dev/shm`). If (b) is computed on the CPU from the host
copy, a decoding request holds no attention blocks in the pool: the next book starts at once, every decode step
carries all decoding requests, and decode rows can ride in prefill steps (the CPU works while the GPU runs the
chunk's attention). Rules: README l.131 / l.267 allow CPU offload of weights and KV cache inside the container's
memory limit; the computation stays exact (fp32 on the CPU side). This is different from the CPU decode rejected
at 11:00 (that one moved the weight read to the CPU: 320 ms per step).

**Kernel prototype** (`scripts/lab/attn_cpu.c`; AVX2 + FMA only, as on the evaluation's EPYC 7543; OpenMP; e4m3
decoded with integer operations, online softmax per piece, pieces merged by log-sum-exp; self-check against a
double-precision scalar reference: max abs difference 7e-6). Local Xeon Silver 4416+ (20 cores), context in 9
layers x (K + V), cache-cold:

| context | queries per KV head | threads | per decoder-step (9 layers) | core-seconds |
|---|---|---|---|---|
| 136k | 8 (2 rows x 4 heads) | 20 | 100 - 112 ms | 2.0 |
| 136k | 4 | 20 | 81 ms | 1.6 |
| 136k | 12 | 20 | 134 ms | 2.7 |
| 136k | 8 | 10 | 178 ms | 1.8 |
| 136k | 8 | 1 (2 layers) | 411 ms | 1.85 per 9 layers |
| 136k | 8 | 40 (SMT) | 98 ms | no gain from SMT |
| 255k | 8 | 20 | 186 ms | 3.7 |

Scales linearly with cores and context; about 60 % of the cost is the FP8 decode (1.2 core-s fixed + 0.1 per
query), so a pre-widened fp16 copy (F16C) should roughly halve it at twice the memory traffic (25 GB/s used here).
Extrapolated to 64 EPYC cores at equal per-core speed: ~31 ms per decoder-step for a mean book, ~150 ms per step
with five summaries decoding at once, against a step cadence of 270 - 540 ms (one prefill chunk). Total CPU demand of
a run: ~40k decoder-steps x 2 core-s = 80k core-s = 1250 s of 64 cores inside a ~3500 s run. Feasible **if the
container gets the machine's cores** (the organizers never answered how many CPUs the container has -> needs a
runtime check with the present path as fallback).

**What it would buy** (`sim_eval.py`, P = 3230 s, shuffled, EDF, 20 seeds; first column reproduces v0.13.0's 54 %):

| arrival model (rate, θ) | now (D 1350) | D 600 | D 400 | D 200 | D 200 and P / 1.1 |
|---|---|---|---|---|---|
| 0.1 req/s, 2.8 | 54 % (4617 s) | 74 % | 82 % | 89 % (3468 s) | 97 % (3175 s) |
| 0.06, 1.5 | 51 % | 65 % | 71 % | 78 % | 89 % |
| 0.05, 1.2 | 53 % | 70 % | 77 % | 83 % | 92 % |
| 0.045, 1.0 | 55 % | 74 % | 81 % | 87 % | 94 % |

All requests pass in 0 - 9 of 40 seeds at D 200 (0 - 5 at D 400). So this is the largest exact lever found so far
(total 4580 s -> ~3450 - 3650 s, SLO pass 54 % -> ~75 - 90 %), and it corrects the 11:30 note: "3200 - 3800 s" was
too generous, the simulator wants ~3200 s or less for an all-pass, which CPU attention alone does not reach.
Engineering: decode rows must leave the FlashInfer path (per-layer GPU -> CPU -> GPU hand-over of q and the
result), the request's blocks must be released while it still runs (tail tokens and generated tokens in a private
host buffer), GDN state stays in the pool, the scheduler must stop charging blocks for such a request; several
days, with a fallback when few CPUs are visible. Not started.

**Kernel, second pass (12:55 - 13:00).** The first version was memory-latency bound, not compute bound: it walked
the context head by head (256 of every 1024 bytes, so the hardware prefetcher restarted at every page), and the
query count was a run-time value, which kept the accumulators in memory. Version in `scripts/lab/attn_cpu.c` now:
all four KV heads of a key in one sequential sweep, tiles of 16 keys, software prefetch of the tile's V, loops
specialised for 4 / 8 / 12 queries; `-DHALF` reads a pre-widened fp16 copy instead of FP8. Same self-check (6e-6).

| context, queries | format | threads | per decoder-step | core-seconds |
|---|---|---|---|---|
| 136k, 8 | FP8 | 20 | 72 ms | 1.43 |
| 136k, 8 | fp16 copy | 20 | 60 ms | 1.19 |
| 136k, 4 | FP8 / fp16 | 20 | 71 / 51 ms | 1.43 / 1.03 |
| 136k, 12 | FP8 / fp16 | 20 | 98 / 78 ms | 1.96 / 1.55 |
| 136k, 8 | FP8 / fp16 | 1 | - | 0.99 / 0.82 (per 9 layers) |
| 255k, 8 | FP8 | 20 | 132 ms | 2.65 |

So ~1.0 - 1.4 core-s per decoder-step for a mean book instead of 2.0: ~16 - 22 ms on 64 cores, ~100 ms per step
with five summaries decoding, ~50k core-s (800 s of 64 cores) per run. The numbers above replace the first table's
extrapolation; the conclusions (feasible with the machine's cores, total ~3450 - 3650 s, not an all-pass by
itself) are unchanged.

## 2026-12-16 13:00 - 13:35: CPU attention inside the server, verify mode (`ca_verify2`)

Integration map (sub-agent report + own reading of vLLM 0.34): a 1088-token block is 17 FlashInfer pages of 64
tokens, per layer `[page][head][token][K 256 | V 256]` bytes (HND), 2,228,224 B; the host store keeps a block's nine
attention tensors (8 layers + MTP) back to back in a row of 20,054,016 B, keyed per request by
`RequestOffloadState.group_states[g].offload_keys` -> `manager._policy` chunk ids, pinned with
`_prepare_load` / `complete_load`; only full prompt blocks are stored, so the partial last prompt block and the
generated tokens ("tail") stay on the GPU. `SingleTypeKVCacheManager._remove_blocks_in_range` (the sliding-window
mechanism) frees a request's leading blocks and leaves the null block in their place; the worker's block table is
append-only. Decode rows of <= 32 tokens replay CUDA graphs (no Python hooks) -> eager while a request is on the
CPU path.

Code (uncommitted): `aisc_patches/cpuattn.c` (library: pthread pool, both page layouts, any number of requests per
call, returns the output and log2-sum-exp per row and head; checked against a float64 numpy reference in
`scripts/lab/test_cpuattn.py`, max abs difference 1e-5) and `aisc_patches/cpuattn.py` (`AISC_CPUATTN=verify|on`):
scheduler side registers a decoding request once all its full prompt blocks are ready in the host store and pins
them; worker side plans a second FlashInfer wrapper over the tail pages of those rows, runs the CPU kernel over the
host blocks while the GPU runs the stock kernels, and merges both parts by their log-sum-exp weights.

`ca_verify2` (dev39 + working tree mounted, books 18 and 5, one summary + one next each, verify mode = both paths,
stock result kept): 10,600 layer calls compared, relative difference of the merged result to the stock decode
kernel **mean 2.7e-3, max 4.6e-3** (the stock output is BF16: 2^-9 relative rounding per element), body weight
0.2 - 0.8 of the attention mass, all nine tensors including the MTP head's. CPU time 10.6 ms per layer call for the
83k-token book with 18 threads (95 ms per decode step; the microbenchmark predicted ~55 ms, the difference is
unexamined). 0 errors, answers produced as usual. So host addressing, page layout, merge convention and row mapping
are right.

## 2026-12-16 13:37 - 14:20: generic rows, release mode (`ca_verify2b`, `ca_on2`)

Second version of `cpuattn.py`: rows of registered requests are handled wherever they sit in the batch (a request
that gets a single token in some step is planned by vLLM as a prefill row), the tail kernel is a causal FlashInfer
prefill wrapper (any number of query rows per request, returns the log-sum-exp), no stand-in for vLLM's own
wrappers. In `on` mode the FlashInfer builder gets a copy of the step's metadata in which these rows have their
tail pages shifted to the front and their length shortened, so the stock kernels compute the tail only (their
output for these rows is overwritten by the merged result), and two `schedule()` calls after registration the
request's full prompt blocks go back to the pool (`_remove_blocks_in_range`). CUDA-graph dispatch returns "eager"
while any request is registered.

- `ca_verify2b` (new code, verify): same differences as `ca_verify2` call for call (2.71e-3, 2.96e-3, ...), all four
  answers identical to `ca_verify2`.
- `ca_on2` (release mode, same two books): **0 errors, no preemption, 152 blocks released** (both requests of the
  first book, 76 each), next answers 2 of 2 identical, summaries differ in wording as between any two exact runs
  (798 / 657 tokens against 1126 / 913; gold score 0.347 against 0.342). Peak GPU memory 23198 MiB (same as verify).
- Cost on this machine: a decode-only step with one request on the CPU path takes **125 ms** (stock ~35 - 55 ms
  with CUDA graphs): 9 layer calls x 10.4 ms on 18 threads for 76 blocks + an eager GPU step. So here a lone
  decoding request is 2.5 - 3 x slower on the CPU path; the gain has to come from the freed pool (next book starts
  at once) and from decode rows riding in prefill steps, where the CPU works while the GPU runs the chunk.
  Evaluation machine: 64 cores instead of 20, so ~3 x less CPU time per step if the container gets them.

Kernel after that: jobs are page ranges (8 pages) instead of 2-block ranges (76 blocks gave only 38 jobs for 18
threads), worker threads spin ~3 ms before sleeping (layer calls of a step are a few ms apart). Microbenchmark
1.41 - 1.70 core-s per decoder-step (was 1.8 - 2.0).

Dockerfile: `libcpuattn.so` is compiled in the image (`gcc -O3 -mavx2 -mfma`), `AISC_CPUATTN_DEFAULT` build
argument (empty = off). Running: `ca_b8_on` (eight books, two requests each, shuffled, 0.1 req/s; base 655 s) and
`ca_b8_mix` (same + `AISC_MIX=1088`: a chunk of <= 1088 tokens in every step while something decodes).

**14:36 check.** Q&A 36 comments; the newest (12-16 13:01 KST, another team) asks whether one SLO-failing request
invalidates a submission or a pass-rate criterion exists, whether failure mails can say how many requests failed
and on which metric, and mentions an expected evaluation wait of 30 h+; no organizer reply yet. Leaderboard:
the organizers' repository raised the list limit from 10 to 30 teams (commit 7929b316, 14:26 KST) and the CSV now
shows **28 teams with a valid score** (YunS not among them). So at least 28 teams meet every criterion, including
the latency one: an all-pass does not take exotic methods. Simulator re-fit per assumed arrival rate (θ chosen so
that v0.13.0 gives 54 %): with decode-only time 1350 -> 200 s the pass rate is 84 - 90 % for every rate from 0.042
to 0.1 req/s, with prefill 10 % faster as well 93 - 97 % and all requests pass in 10 - 23 of 40 seeds.

## 2026-12-16 14:20 - 14:55: eight books on the CPU path (`ca_b8_on`, `ca_b8_mix`)

Eight books x (summary + next), shuffled, 0.1 req/s, forced MTP, working tree mounted over dev39.

| run | total | TTFT mean / max | summary TPOT mean / max | summary tokens | notes |
|---|---|---|---|---|---|
| `mix_b8_base` (09:20, stock decode) | 656 s | 244 / 584 s | 59 / 136 ms | 6740 | |
| `ca_b8_on` (`AISC_CPUATTN=on`) | 731 s | 250 / 601 s | 227 / 263 ms | 6878 | 16 requests released 1588 blocks |
| `ca_b8_mix` (+ `AISC_MIX=1088`) | 675 s | 211 / 512 s | 348 / 458 ms | 7206 | same |

0 errors, no preemption, next answers 8 of 8 identical to the base in both runs, summaries differ as usual (gold
score 0.337 / 0.339 against 0.325). **No gain on this machine.** Step profile of `ca_b8_mix`: a 1088-token chunk
step with 5.4 requests riding takes 815 ms against ~650 ms for the chunk alone, a decode-only step with 3.3
requests 302 ms; the CPU kernel takes 28 ms per layer call there (255 ms per step for nine tensors), i.e. with 18
threads the CPU side is the bottleneck as soon as three or more requests decode. All-inclusive cost of a decode
step per request: 37 ms on the CPU path against 35 ms on the stock path - parity, bought with TPOT 6 x higher.
The evaluation machine has 3.4 x the cores for a 2.4 x faster GPU, so the balance is ~1.4 x better there, but this
measurement does not show a gain and the earlier estimate (decode-only time 1350 s -> ~200 s) assumed the CPU work
hides completely behind the chunk's GPU time. It does not: the GPU waits at every attention layer until the CPU
part of that layer is merged. Realistic expectation for the evaluation: decode-only time roughly halved, not
removed (total ~3700 - 3900 s), if the container has the cores.

**What the 28 valid teams say about the load (14:40 note continued).** Two readings of the hidden run were open
since 12-16 03:30: (A) 0.1 req/s with loose thresholds, where a pass needs ~1.4 x our capacity, or (B) ~0.045 req/s
with thresholds near 10 x our own solo time, where v0.12.0 (0.0443 req/s, mail: "not a load problem", the ~8 %
longest requests rejected by the short context) kept up and v0.13.0 (all requests served) ran ~290 s past the
arrivals. 28 teams cannot all be 1.6 x faster than this server, so (B) is now the likelier one. Under (B) the gap is
the work of the longest books (~550 s) minus v0.12.0's slack: **~7 % of the run plus a margin**, which is the size
of what the exact levers can give (decode rows on the CPU path, draft length 2, smaller overheads). The simulator
stays pessimistic for (B) (84 - 87 % with decode-only 200 s) because its thresholds are fitted tightly to the 54 %.

## 2026-12-16 15:00 - 15:50: organizers' answer on the SLO rule, leaderboard history, what a pass needs

**Q&A, organizers 12-16 14:43 KST (comment 37).** (1) One request over its TTFT or TPOT threshold makes the whole
submission invalid - there is no pass-rate criterion. (2) The TPOT threshold is 10 x the Baseline value whatever the
number of output tokens. (3) A repetition guard (detect a repeated passage, drop the token that causes it, take the
next most likely one; same rule for every request, request parameters untouched) is **allowed**. (4) Weight pruning
(2:4, head / layer removal): not allowed. (5) Run-time quantization or low-precision arithmetic on the weights: not
allowed. (6) Lossless weight compression restored to BF16 before use: allowed. (7) Leaving out modules not used for
text: allowed. (8) Run-time intermediate state (activations, hidden-state cache) in another precision: allowed (this
covers the FP8 KV cache). Token pruning / sparse attention: still no answer.

**Leaderboard history** (`rank/rank2026.csv`, 48 commits): reset to empty on 12-01; first valid team 12-10 11:15
KST; **nine valid teams within the first 16 hours** (12-10), ten on 12-11, 28 on 12-16 (list limit raised from 10
to 30 today, so the count between is unknown). New teams entered at ranks 1, 1, 1, 2, 2, 3, 5, 6, 6, 8, 9, 10 of
the list at that time. No scores are published; other teams' public repositories (two found) contain nothing.

**What a pass needs (simulator `sim_rate.py`, all arrival-rate models from 0.045 to 0.1 req/s, threshold slack
fitted to v0.13.0's 54 % in each).** The answer does not depend on the arrival rate:

| total work | pass (requests) | all requests pass (of 24 seeds) |
|---|---|---|
| 4300 s (v0.13.0) | 54 % | 0 |
| decode-only 1350 -> 675 s | 69 - 72 % | 0 |
| decode-only -> 400 s | 78 - 83 % | 0 - 1 |
| decode-only -> 200 s | 85 - 90 % | 1 - 4 |
| prefill / 1.1, decode-only 400 s | 87 - 91 % | 3 - 8 |
| prefill / 1.2, decode-only 200 s (2660 s) | 99 - 100 % | 15 - 23 |
| prefill / 1.5, decode-only 200 s (2170 s) | 100 % | 24 |

Fitted slack: 0.81 at 0.045 req/s, 1.12 at 0.05, 1.58 at 0.06, 2.07 at 0.075, 2.74 at 0.1 (baseline cold TTFT in
units of our own prefill time). Since one failing request invalidates the run, **a valid result needs total work
<= ~2700 s, 1.6 - 1.7 x the present capacity, and that is below the exact prefill alone (2950 s)**. The "7 %" reading
of 14:55 is withdrawn: at a load factor just below 1 the simulator still fails 10 - 20 % of the requests. Caveat: the
simulator is non-preemptive and single-server, the real server interleaves; it was calibrated on the same structure.

Consequence: no exact lever (decode rows on the CPU, draft length 2, pairing) reaches a valid result; they move the
pass rate from 54 % to 80 - 90 %. A valid result needs the prefill to become ~1.5 x cheaper, which only an
approximate prefill attention can give (attention is ~60 % of a 130k-token prefill). The measured window variant
(12-16 03:40, 05:40) lost 3 of 60 requests (two looping summaries, one flipped short answer); the loop guard is
now explicitly allowed. Next: a selection that keeps more of the attention mass than a plain window (block top-k),
measured first as captured attention mass, then end to end.

## 2026-12-16 15:10 - 15:25: where the prefill attention mass sits (`AISC_ATTN_MASS=1`, run `sp_mass`, stopped early)

Diagnostic in `attn_seg.py`: the exact path with 2176-token segments returns the log-sum-exp of every segment, so
the share of each query/head's attention mass per segment is known. Always kept: segment 0 (first 2176 tokens) and
the last segment (the chunk itself and up to 2176 tokens before it). Numbers = mean share of the mass that is lost,
per attention layer (seven layers report; the eighth is skipped by the dead-code path on non-final chunks), book 4.

| context | nothing else kept | + 4 most recent blocks | + best 4 blocks (hindsight) | + 8 most recent | + best 8 (hindsight) |
|---|---|---|---|---|---|
| 15k - 35k tokens | 26 - 42 % | 12 - 18 % | 9 - 17 % | 3 - 8 % | 3 - 7 % |
| 35k - 87k tokens | 27 - 48 % | 18 - 32 % | 16 - 32 % | 12 - 24 % | 11 - 22 % |

- A quarter to a half of the attention mass of an average query lies in the far context, in every layer.
- It is **diffuse**: choosing the blocks with hindsight (per chunk or per KV head, from all queries or from 64
  sampled ones) keeps barely more than the most recent blocks do. There are no few "important" blocks, so block
  top-k selection cannot work, and a window drops 15 - 30 % of the mass - consistent with the lost requests of the
  window runs.
- Diffuse mass suggests the other family: keep a **uniform subsample** of the far pages and add log2(stride) to its
  log-sum-exp (an unbiased estimate of the far part). Next diagnostic `AISC_ATTN_ERR=1` measures the relative error
  of the attention output itself for window / strided schemes (run `sp_err`).

## 2026-12-16 15:15: repetition loops in past outputs (`scratchpad/scan_rep.py`)

4193 distinct outputs of 217 past runs, tokenized: an exact repeated 32-token n-gram occurs in 2.1 % of the
summaries (63 of 3022; all of them run to the 1200-token limit; mean gold score 0.234 against 0.361) and in none
of the 1171 short answers. Of the 18 summary outputs that scored below 0.6 x the median of their own request,
**16 are loops** (requests 12, 19, 14, 63, 40, 1; requests 48, 54, 56, 79 loop often at a lower but stable score).
So nearly every per-request accuracy failure of a summary is a loop, in the exact builds too.

New `aisc_patches/loopguard.py` (vLLM logits processor, `--logits-processors aisc_patches.loopguard:LoopGuard`,
`AISC_LOOPGUARD=N`, default 32): a candidate token that would complete an N-gram already present in the request's
own generated text is removed, so a loop is cut after 31 repeated tokens; other text is untouched; same rule for all
requests (explicitly allowed by the organizers on 12-16). Works on the draft rows of speculative decoding. Offline
test against a plain-Python reference (`scratchpad/test_loopguard.py`, run inside the image): 2063 rows, 373 with a
ban, 0 mismatches. Runs queued: `lg_on4` (books 12, 19, 54, 56 with the guard) and `lg_ref4` (same without).

## 2026-12-16 15:25 - 16:35: repetition guard, first runs (`lg_on4`, `lg_ref4`)

Books 12, 19, 54, 56 x [summary + next], book order, forced MTP, working tree over dev39.

| request | no guard (`lg_ref4`) | 32-gram guard (`lg_on4`) | past runs (median / loop score) |
|---|---|---|---|
| en_sum/12 | 0.355, 899 tokens | 0.299, 1200 tokens | 0.333 / 0.06 - 0.09 |
| en_sum/19 | 0.362, 848 tokens | 0.322, 1087 tokens | 0.321 / 0.06 |
| en_sum/54 | 0.375, 745 tokens | 0.177, 1200 tokens | 0.099 / 0.093 |
| en_sum/56 | 0.065, 1200 tokens (loop from token 76) | 0.073, 1200 tokens | 0.065 / 0.065 |

- The guard works mechanically: server starts with the processor, 0 errors, 54 guarded rows in 2000 steps, no
  repeated 32-gram in any output, the four short answers identical to the run without it, TPOT unchanged
  (23 / 34 ms).
- This pair does not measure its benefit: the summaries of two exact runs differ anyway (the unguarded run happened to
  have no loop in 12, 19 and 54, the guarded one entered the loop state in 54 and 56). What the guarded outputs show:
  a 32-gram rule alone is too weak for short-period loops - `The text is **"The Monk"**? No.` (12 tokens) repeats
  two and a half times, then one word changes and it goes on to the token limit (54: 0.177 instead of the usual
  0.093 of a full loop; 56: 0.073).
- Past outputs, stricter rules (loop = repeated 32-gram, 63 of 3026 summaries): "a 12-gram may not occur a third
  time" fires in 61 of the 63 loops and in 0.51 % of the other summaries (the examples are small loops that
  escaped on their own); "8-gram a fourth time" 62 / 63 and 0.71 % (some are long names); 6-grams fire in 3 - 7 %.
  Guard extended to a rule list, default `AISC_LOOPGUARD=32:1,12:2` (offline test: 2063 rows, 0 mismatches);
  run `lg2_on4` queued.

## 2026-12-16 16:27 - : output error of sparse prefill attention (`AISC_ATTN_ERR=1`, run `sp_err`, books 4 and 8)

For every prefill chunk and attention layer the exact result is compared with schemes that keep the first 1024
tokens, the chunk and its recent past, and a part of the far context. Relative L2 error of the attention output per
head (mean over heads; worst head in brackets), context 40k - 90k tokens, seven layers:

| scheme | tokens attended | error |
|---|---|---|
| exact via the sampling kernel with stride 1 (self-check) | 100 % | 0.2 % |
| window 16k | 36 % | 9 - 17 % (22 - 45 %) |
| window 4k | 14 % | 16 - 28 % (33 - 63 %) |
| every 4th token of the far part, weighted, + 4k recent | 35 % | 7 - 11 % (18 - 28 %) |
| every 8th token | 25 % | 9 - 15 % (24 - 35 %) |
| every 16th token | 19 % | 13 - 19 % (30 - 47 %) |
| every 32nd token | 17 % | 16 - 24 % (37 - 68 %) |
| every 8th page (64 tokens) | 25 % | 10 - 18 % |
| every 8th page, unweighted | 25 % | 13 - 22 % |

Sampling with the log2(stride) weight is better than a window of the same cost (7 - 11 % against 9 - 17 % at a third
of the tokens) and token-level sampling is better than page-level, but the error is still ~10 % of the attention
output per layer: the far mass is spread over many blocks yet peaked on individual tokens inside them, so neither
selection nor sampling approximates it cheaply. Real path implemented anyway for an end-to-end reading
(`AISC_ATTN_SP=<stride>`, `AISC_ATTN_SP_RECENT`, default off): run `shape_s3_sp4` (30 books, stride 4, with the
guard) queued against `shape_s3_ours`.

`sp_err` finished 16:48. Longer contexts (mean error over heads, range over the seven layers):

| scheme | 90k - 160k: tokens / error | 160k - 250k: tokens / error |
|---|---|---|
| window 16k | 17 % / 11 - 23 % | 10 % / 13 - 29 % |
| every 4th far token, weighted | 30 % / 6 - 12 % | 28 % / 5 - 12 % |
| every 8th | 18 % / 8 - 16 % | 16 % / 7 - 17 % |
| every 16th | 12 % / 10 - 21 % | 10 % / 9 - 22 % |
| every 16th + 16k recent | 22 % / 8 - 18 % | 15 % / 8 - 18 % |

At equal cost the weighted sample has about half the error of the window, and the error does not grow with the
context, but it stays near 10 % per layer. Next diagnostic (`sp_err2`, books 4 and 54): score every far token with
32 or 128 sampled query rows of the chunk (3 - 6 % of the exact cost), keep the top 1/16 - 1/4 per KV head exactly
and sample the rest (`q32:8+t16` etc.) - tests whether the peaks are shared by the queries of a chunk.

`lg2_on4` (17:22, rules 32:1 + 12:2, 210 guarded rows): en_sum/12 0.240, /19 0.322, /54 0.115, /56 0.074 - no better
than the 32-gram rule alone (0.299, 0.322, 0.177, 0.073). The loops of 54 and 56 are a title-guessing spiral
(`The text provided is **"The Neb"**? **No.** ... **"The Ned"**? ...`): excluding tokens only makes the model vary
the wording, it does not leave the state. Conclusion: the guard removes verbatim repetition and is free of false
positives with the 32-gram rule (kept as the default, off unless the processor is passed to vLLM), but it does not
turn a looping summary into a good one; it is a small gain (loop scores 0.07 - 0.30 instead of 0.06 - 0.09), not a fix.

## 2026-12-16 17:22 - 17:42: token selection by sampled queries (`sp_err2`, books 4 and 54, stopped in the last book)

Every far token is scored with the attention mass it gets from 32 or 128 sampled query rows of the chunk; the top
1/16 - 1/4 per KV head is attended exactly, the others are sampled every 16th or 32nd with the weight
(`q<rows>:<1/top>+t<stride>`). Mean relative error over heads, range over the seven layers:

| scheme | 40k - 90k: tokens / error | 90k - 160k | 160k - 235k |
|---|---|---|---|
| window 16k | 36 % / 9 - 17 % | 17 % / 10 - 26 % | 10 % / 11 - 32 % |
| every 4th token | 35 % / 7 - 11 % | 30 % / 5 - 13 % | 28 % / 5 - 14 % |
| q32, top 1/8 + every 16th | 30 % / 6 - 10 % | 23 % / 5 - 9 % | 21 % / 4 - 9 % |
| q128, top 1/8 + every 16th | 30 % / 5 - 8 % | 23 % / 4 - 8 % | 21 % / 4 - 7 % |
| q128, top 1/16 + every 16th | 24 % / 6 - 11 % | 18 % / 5 - 10 % | 16 % / 5 - 10 % |
| q32, top 1/4 + every 16th | 40 % / 4 - 7 % | 34 % / 4 - 7 % | 33 % / 3 - 6 % |

Selection by sampled queries is real (a third of the window's error at about the same cost), yet 4 - 7 % of the
attention output per layer remains with a fifth of the tokens: the peaks are specific to each query, which is the
12-07 finding again ("attention over a 100k-token book is diffuse ... no usable sparsity"). No cheap approximation of
this model's prefill attention is accurate to the ~1 % of the FP8 cache noise. The implemented `AISC_ATTN_SP` path
(plain stride) is not run end to end for now.

## 2026-12-16 17:43 - : emulation of the evaluated run at the evaluated load factor (`c37_h2_rate_k5.25`, `_k6.3`)

Why: the threshold slack fitted by the simulator is 0.8 - 1.1 for an arrival rate of 0.045 - 0.05 req/s and 2.7 for
0.1 req/s. The baseline computes the same FLOPs with the same kind of kernels on the same card, so a baseline cold
TTFT of ~1 x our own prefill time is the physically plausible value, i.e. the slow-arrival reading. Under it
v0.13.0 ran at a load factor of 0.045 / 0.0415 = 1.085. The simulator is single-server and non-preemptive, so its
statement about load factors below 1 ("still 10 - 20 % fail") is not reliable; the real server interleaves. Runs:
the v0.13.0 image (cand37, nothing mounted, forced MTP), 86 books x [summary + next], shuffled, arrival rate set for
a local load factor of 1.085 (`TIME_SCALE=5.25`; local work for this set 9798 s) and then 0.9 (`6.3`). Reading:
share of requests with TTFT <= X x the local solo estimate (X ~ 5 - 8 corresponds to the 10 x baseline threshold
because the local run is more prefill-heavy than the evaluated one). If 1.085 reproduces ~54 % and 0.9 passes
everything, the gap is ~17 % of capacity and the exact levers (decode rows on the CPU, draft length 2) are enough.

## 2026-12-16 17:46 - 18:05: organizers allow prompt selection before layer 0; `aisc_patches/prune.py` (AISC_PRUNE)

Q&A reply of 16:39 KST to another team's two questions: (1) training-free token / block selection on the prompt
before prefill ("원본 prompt 전체를 분석하여 중요 토큰/블록을 선별한 뒤 모델 prefill에 투입") - **allowed**;
(2) token eviction or skipped layer computation inside the model - **not allowed**. So the sparse attention work of
this afternoon (`AISC_ATTN_SP`, inside the model) stays unshipped, and the load-factor emulation (`c37_h2_rate_k5.25`,
stopped after 20 min) lost its purpose: the work per request can now be cut by a large factor instead of 17 %.

`prune.py` (text level, before tokenization, wraps `BaseRenderer._tokenize_prompt` outside `tokreuse`): pure deletion
of blocks of the long middle part of the prompt; first 6000 and last 3000 characters verbatim.
- skeleton (depends on the document only, so siblings share a prefix): blocks of ~1200 characters cut at line /
  sentence ends; strata of `2 / ratio` blocks, the 2 with the most mentions of the document's frequent proper names
  are kept (`sal`), or evenly spaced blocks (`uni`). Budget `max(ratio x body, 100k chars)`; prompts below 130k
  characters are untouched.
- focus (on top, at most half the budget): places quoted by the end of the prompt. A word 3-gram of the last 3000
  characters that occurs <= 3 times in the body marks its positions (weight 1 / count); marks worth >= 2 within 300
  characters are a quoted place; worth >= 5 (a quoted sentence) keeps +-3000 characters, a weaker one its block.

Offline check on the 86 books x (1 summary + 3 next + 2 blank), ratio 0.33 (`scratchpad/prune_lab.py`): kept share
0.355 (summary) / 0.368 (next) / 0.363 (blank) of the characters (tokens: same share); the passage, its true
continuation and all four candidates are present in 258 / 258 next prompts, the blank sentence in 171 / 172;
selection takes 72 ms per prompt (max 147 ms). First GPU run: `pr_sal33_k2.9` = the scenario of `c37_h2_emul_k2.9`
(86 books x [summary + next], shuffled, k = 2.9; cand37 needed 9798 s and was fully backlogged), dev39 + mount.

## 2026-12-16 18:05 - 19:38: first run with prompt selection (`pr_sal33_k2.9`, ratio 0.33, mode sal, no pointed mode)

Scenario of `c37_h2_emul_k2.9` (86 books x [summary + next], shuffled, k = 2.9), dev39 + mounted tree.

| | cand37 full prompt (`c37_h2_emul_k2.9`) | ratio 0.33 |
|---|---|---|
| duration | 9798 s | 5281 s (1.86 x) |
| errors | 0 | 0 |
| summary mean ROUGE-Lsum | 0.3501 | 0.3515 (1.004 x; 1.007 x the mean of five full-prompt runs) |
| summary, lowest ratio to the full-prompt run | - | 0.76 (book 57), p10 0.87, median 1.00; none below 0.6 x of any of 5 references |
| next mean | 0.9396 | 0.9385; 82 of 86 outputs identical |
| TTFT / est at this load | p50 25.6, max 93 | p50 3.7, p90 9.6, max 20.9 (still over capacity at k = 2.9) |

- The summaries do not suffer from reading a third of the book: the mean is unchanged, the two books that loop with
  the full prompt (54: 0.099, 56: 0.065) give normal summaries (0.323, 0.150), and 5 summaries hit the 1200-token
  limit against 6.
- next: two answers changed between right and wrong, one in each direction (67/0 right -> wrong, 26/0 wrong ->
  right), and 49/0 is wrong in both with a different wrong option (score 0.0 against 0.1). Per-request floor: 67/0
  and formally 49/0 are below 0.6 x. The full-prompt runs flip ~1 % of such answers between themselves as well
  (12-08), so this is the known near-tie risk, but it is not smaller with the selection.
- Prefix cache hits: 0 % (the two requests of a book differ after the first quoted place and arrive far apart), so
  every request is a prefill of its own: 2 x est(0.36 n) per book instead of est(n). Hence the gain of 1.86 x and
  not more. Next: the pointed mode (questions that quote the book keep a 6 % skeleton and the quoted places:
  12 - 13k tokens instead of 47k; offline 258 / 258 next and 172 / 172 blank evidence kept), run `pr_q_pt` =
  the 430 questions of the public-style workload (3 next + 2 blank per book) against `c11_all86_k3`, `c10_all86_*`.

## 2026-12-16 19:39 - 20:26: questions with the pointed mode (`pr_q_pt`, 430 questions = 3 next + 2 blank x 86 books)

`prune.py` now takes the task text (after the last "\n\nTask:", else the last paragraph; chat template markers
ignored) and, if that text quotes the document, keeps a 6 % skeleton (floor 24k characters) plus every quoted place
with at least 1500 characters on both sides (3000 for a quoted sentence). Offline: 258 / 258 next and 172 / 172
blank evidence present, 0 of 86 summaries taken for a pointed task, prompts of 9 - 21k tokens (mean 12 - 13k).

| | full prompt (mean of `c11_all86_k3`, `c10_all86_k3`, `c10_all86_k2.2`, `c11_all86_k2.2`) | pointed |
|---|---|---|
| next (258) mean score | 0.9169 | 0.9606 |
| blank (172) mean score | 0.9743 | 0.9810 |
| right in every reference, wrong now | - | 2 (next 8/2, 48/0) |
| wrong / worse in the reference, right now (>= 1 / 0.6 x) | - | 14 - 15 |
| below 0.6 x between two full-prompt runs | 0 - 1 of 430 | 2 of 430 |
| run | - | 430 requests in 2377 s at 0.2 req/s arrivals (5.5 s per question), 0 errors |

The answers get better on average (the passage is easy to find in 12k tokens), but two answers that all four
full-prompt runs have right are wrong, with the passage, its continuation and the candidates all present and
contiguous in the selected text: the model picks a later sentence of the same scene. So the per-request floor risk
of a multiple-choice answer is ~0.5 % per question with the selection against 0 - 0.2 % between exact runs; the
summaries carry no such risk (previous section). Not reducible by keeping more text around the passage (it is
there); it is the price of changing the context at all.

## 2026-12-16 20:26 - 21:05: summaries at ratio 0.2 (`pr_sum_sal20`, 86 summaries only) - rejected

Mean 0.3471 = 0.994 x the full-prompt mean, but book 12 falls into a loop (0.074 against 0.33 - 0.36, 1200 tokens)
and the low end is wider (57: 0.72 x, 136: 0.73 x, 73: 0.74 x). Ratio 0.33 had none below 0.76 x. The ratio stays
0.33; the load does not need more (next section) and the loop risk per summary is what the floor of 60 % punishes.
Client change for such runs: `ONLY=kind,...` in `scripts/bench_scaled.py` (questions are generated as usual, only
the listed kinds are sent, ids / prompts / golds equal the full scenario).

## 2026-12-16 21:06: cand40 = cand37 + prompt selection (0.33) + repetition guard

Image `aisc2627:cand40` (sha256:2ebe68bd...), built from the working tree with the cand37 arguments plus
`--build-arg AISC_PRUNE_DEFAULT=0.33 --build-arg AISC_LOOPGUARD_DEFAULT=1`; the environment differs from cand37 by
`AISC_PRUNE=0.33`, `AISC_LOOPGUARD_ON=1` (and the unused `AISC_ATTN_WIN=0`, `AISC_CPUATTN=`). Not pushed.
- `entrypoint.sh`: `AISC_LOOPGUARD_ON=1` appends `--logits-processors=aisc_patches.loopguard:LoopGuard` to
  `VLLM_EXTRA_ARGS` at the top of the script. A first build added it to the argument list at the bottom, which the
  MTP start paths (trial, fixed pool) do not use - found on the first start (no "loopguard" line in the log),
  fixed, rebuilt, the run restarted.
- Why the guard is in: a loop is the one way a summary falls below the per-request floor, loops come and go
  between runs of the same prompts (12-16 15:15: 2 % of summaries), and the 32-gram rule turned two of four looping
  summaries into normal ones with no false positive in ~3000 loop-free outputs. Allowed by the organizers (12-16).
- `prune.py` fuzzed offline (no newlines, no spaces, CJK, random characters, a task quoting the head, empty task):
  no exception, output always the input with spans deleted.
Validation on the image as shipped, forced MTP path (`scratchpad/val_c40.sh`): `c40_h2_k2.9` (86 books x
[summary + next], shuffled, k = 2.9 = 1.8 x the load factor read for the evaluation), then `c40_pub_k1.5`
(86 books x 6 requests, k = 1.5).

## 2026-12-16 21:16 - 22:28: cand40 as shipped under 1.8 x the evaluated load (`c40_h2_k2.9`)

| | cand37 (`c37_h2_emul_k2.9`) | cand40 |
|---|---|---|
| duration (arrivals span 4988 s) | 9798 s | 4232 s, queue 0 - 3 requests throughout |
| errors | 0 | 0 |
| TTFT / est(full prompt): p50 / p90 / max | 25.6 / 56 / 93 | 0.33 / 0.93 / 1.63 |
| TPOT p50 / max | 36 / 191 ms | 85 / 194 ms (worst 3.5 x solo) |
| summary mean | 0.3501 | 0.3464 (0.993 x the mean of five full-prompt runs) |
| next mean (86) | 0.9396 | 0.9906 (85 right) |
| below 0.6 x | - | 2: summary 19 loops (0.086, guard acted 35 times), next 56/0 right -> wrong |

The latency problem is gone with room to spare: every TTFT is within 1.63 x the solo estimate of the full prompt
at 1.8 x the load factor at which v0.13.0 was evaluated (threshold ~ 5 - 8 x in these units). What is left is the
per-request accuracy floor: one looping summary and one changed answer in 172 requests.

## 2026-12-16 22:30 - 23:19: which guard rule ends a loop (`scratchpad/lglab/`, lab server dev39 + mount)

The looping summaries are a "which book is this" spiral: one short claim repeated with small variations
(`The text provided is the story **"X"** is incorrect. The story is **"X"** is a misnomer. ...`), which a 32-gram
rule does not see. Lab: seven looping summaries of past runs (books 19, 12 from the selection runs; 56, 54, 63, 14, 1
from full-prompt runs) are continued from a prefix of the looping output appended to the (selected) prompt, with the
guard rules switched between rounds through a file (`AISC_LOOPGUARD_FILE`, development only; `|k` makes the last
k prompt tokens count as generated so the guard sees the prefix as its own output). Score = ROUGE-Lsum of prefix +
continuation; a normal summary is 0.25 - 0.40, 0.6 x the reference is ~0.19 - 0.22 (book 56: 0.09).

| prefix | no guard | 32:1 | 6:4 + 32:1 | 5:3 + 32:1 | others |
|---|---|---|---|---|---|
| up to the first repeated 16-gram | 7 loop (0.07 - 0.14) | 0.22 - 0.36, 56: 0.09 | - | - | 12:1 0.15 - 0.40; 10:1 0.15 - 0.41; 8:1: 14 loops (0.10); 6:2 0.16 - 0.37 |
| first 24 tokens | 2 loop (56, 14) | 0.15 - 0.40 | - | - | 16:1 0.13 - 0.40; 12:1: 19 0.18, 14 0.14; 10:1 0.13 - 0.43 |
| first 300 tokens, counted as generated | 7 loop | 0.20 - 0.35, 56: 0.14 | 0.21 - 0.38, 56: 0.09 | 0.22 - 0.37 | 8:3 + 32:1: 54 0.11, 1 0.18; 12:1: 19 0.14, 1 0.17 |
| first 150 tokens, counted as generated | - | **4 of 7 still loop** (0.07 - 0.17) | 0.25 - 0.39, 56: 0.17 | 0.23 - 0.37 | 7:3 + 32:1: 19 0.18; 6:3 + 32:1: 19 0.09 |

- The 32-gram rule alone is not enough (the failure of `c40_h2_k2.9` reproduced at depth 150). A cap on how often a
  short n-gram may occur ends the spiral: `6:4` (a 6-gram at most four times) and `5:3` rescue all 14 replays.
- Cost on ordinary text (1598 loop-free summaries of past runs): 5:3 acts on 19.6 % (names of several tokens
  mentioned a fourth time), 6:4 on 2.4 % (2.7 tokens each), 7:3 on 0.4 %; none acts on a short answer.
- Chosen: `AISC_LOOPGUARD` default `6:4,32:1`. **cand41** = cand40 with this default (sha256:ccba0896...).
  Validation chain on the image as shipped (`scratchpad/val_c41.sh`, from 23:20): `c41_h2_k2.9`, `c41_def_pub_k1`
  (the image's own start path on this card, public sample), `c41_pub_k1.5`, `c41_h2_k5.25`.

## 2026-12-16 23:20 - 2026-12-17 00:36: cand41 as shipped under 1.8 x the evaluated load (`c41_h2_k2.9`)

Same scenario as `c40_h2_k2.9` (86 books x [summary + next], shuffled, k = 2.9, forced MTP path, nothing mounted).

| | cand40 (guard 32:1) | cand41 (guard 6:4 + 32:1) |
|---|---|---|
| errors / duration | 0 / 4232 s | 0 / 4255 s |
| TTFT / est (full prompt, solo) | max 1.63 | p50 0.37, p90 1.11, max 1.90 |
| TPOT | max 194 ms | p50 93, max 174 ms |
| summary mean (ratio to the full-prompt mean) | 0.3464 | 0.3546 (1.016), min 0.159, lowest ratio 0.76 (book 8) |
| summaries below 0.6 x | 1 (book 19 loops, 0.086) | **0** (no summary below 0.15; 6 at the 1200-token limit as before) |
| next | 0.9906, 56/0 right -> wrong | 0.9906, **the same 56/0 right -> wrong** (6 wrong -> right) |
| guard | 35 guarded rows | 21 guarded rows in 20000 steps |

- The summary loop is gone in this run and the guard costs nothing visible (mean summary score up, not down).
- `en_sum_next/56/0` gives the same wrong option (D instead of A) in cand40 and cand41, and the right one with the
  full prompt and with ratio 0.33 without the pointed mode: not noise between runs but an effect of the short
  context on this question. The evidence is intact (passage and its next sentence are adjacent in the kept text);
  option D is a sentence 1300 characters further on in the same scene. The official generator draws the three
  wrong options from sentences 5 - 50 sentences away from the right one, so all four are always near the passage.
- What a wrong answer costs: a wrong **next** option scores 0.1 - 0.19 (fatal against a baseline 1.0); a wrong
  **blank** name scores 0.6 - 0.89 ("The answer is" matches), i.e. at or above the floor. Count over the runs with
  the pointed mode against full-prompt references: next right -> wrong 2 of 258 (`pr_q_pt`: 48/0, 8/2) and 1 of 86
  (here) = 0.9 % per next question; full-prompt runs among themselves ~0.1 - 0.4 %.

The remaining chain was cut after `c41_def_pub_k1` to use the GPU for a question lab (`scratchpad/qlab/`): the
same next questions (344 with full-prompt references + 344 new, seed 7) under several selection settings, the
selection done on the client and cand41 serving with `AISC_PRUNE=0`.

## 2026-12-17 00:37 - 00:50: cand41 on its own start path dies in the guard (`c41_def_pub_k1`) -> cand42

`c41_def_pub_k1` = cand41 as shipped without the forced MTP path (on this card the entrypoint chooses MTP off),
public sample. The engine died at the first step with three requests decoding together:

    loopguard.py apply: gen_ub = ctx.seq_lens_upper_bound_np - rs.prompt_len.np[ctx.idx_mapping_np]
    ValueError: operands could not be broadcast together with shapes (4,) (3,)

- Cause: `seq_lens_cpu_upper_bound` is allocated with `num_reqs_padded` entries (model_runner.py:1606), i.e. the
  batch size of the captured FULL decode graph (1, 2, 4, 8, 16), and `idx_mapping_np` has the real number of
  requests. With speculative decoding (MTP path) decode steps are not padded, which is why every run on the forced
  MTP path (cand40, cand41: > 20000 guarded steps) went through. Without MTP, three decoding requests = padded to 4.
- An exception in a logits processor kills the engine: every request after it fails. Which path the evaluation
  card takes is decided by its free memory at start; cand41 would have been a run of errors on the non-MTP path.
- Fix (cand42, sha256:13264a5f...): the bound is sliced to the real number of requests, and `apply` is wrapped: on
  any exception the guard logs `loopguard: disabled after error ...` and passes logits unchanged from then on
  (same policy as the selection patch). Validation must grep for that line.
- Lesson: a patch that is only exercised on one start path is not validated. Both paths (forced MTP, the image's
  own choice) are run for every candidate from now on, each with >= 3 requests decoding together.

Q&A / leaderboard 00:50: 40 comments (two new questions of other teams, no answer yet: fixed smaller
`--max-model-len`, scope of "weight"); leaderboard file regenerated 23:07 KST, 30 teams.

## 2026-12-17 00:46 - 01:00: cand42 on its own start path (`c42_def_pub_k1`)

Same run that killed cand41 (public sample, 60 requests, k = 1, MTP off on this card): 0 errors, 0 tracebacks,
no `loopguard: disabled`, guard active (0 guarded rows in 4000 steps: no summary came near a loop), official
throughput 0.1017 req/s, TTFT / est max 2.37 (98 % within 2 x), TPOT p50 148 / max 213 ms, server peak 22.3 GiB.

## 2026-12-17 01:05 - 03:05: question lab (`scratchpad/qlab/`): how much context a quoting task should keep

Server cand42 as shipped, forced MTP path, `AISC_PRUNE=0`; the selection is done on the client with `prune.py`
and the settings below, so one server serves every variant. 688 next questions: 258 + 86 with full-prompt
references (scenarios n3b2, n1b0) and 344 new ones (seed 7, 4 per book).

| variant | pointed-mode settings | prompt tokens (mean) | next wrong vs gold | below 0.6 x a full-prompt run (of 344) |
|---|---|---|---|---|
| t0 | pad 400, no skeleton | 4.0k | 15 (2.2 %) | 2: `42/0` right -> wrong, `64/2` other wrong option (0.0 vs 0.08) |
| s0 | pad 1500 / 3000, no skeleton | 5.7k | 21 (3.1 %) | 2: `49/1`, `93/0` |
| v0 | cand42 default: pad 1500 / 3000, skeleton 6 % (>= 24k chars) | 13.7k | 26 (3.8 %) | 3: `8/2`, `48/0`, `56/0` |
| (full prompt, earlier runs) | - | 100 - 250k | ~6 - 8 % | (reference) |

- 8 questions are wrong in every variant (mostly with the full prompt too, same option: sentence splitting of the
  generator, e.g. `19/0`, `72/1`, `90/2`). The rest is noise of the model on this task: wrong only in t0: 7, only in
  v0: 18 (McNemar p ~ 0.04). Less context -> fewer wrong next answers, monotone from the full prompt down to 4k.
- It is not a matter of evidence: in t0 `42/0` the kept text is three blocks (3.4k tokens), the passage is
  followed directly by the right sentence, and the model answers a sentence from the paragraph before.
- Each variant loses its own 2 - 3 of 344 against the full-prompt runs (0.6 - 0.9 %): any change of the context
  moves near-tie answers. No selection setting removes this.
- **Blank questions do not survive the smallest context**: t0 on the 172 blank questions of n3b2: 17 wrong, **5
  below 0.6 x**, all of the same kind - the model leaves the answer format and comments on the text ("The provided
  text contains a mix of excerpts ...", "The sentence ... does not appear ..."), score 0.04 - 0.24. With the
  default (skeleton kept) no answer of 172 blank + 344 next (`pr_q_pt`, `c41_h2`) or of the 688 lab questions left
  the format. A prompt that no longer reads like a book invites a comment instead of an answer: the skeleton stays.
- Next: blank under pad 400 + skeleton 6 % (b1), pad 400 + skeleton 2 % / 8k chars (b2), no skeleton + wide pad
  (b3), then next under the smallest setting that keeps blank clean.

### 03:05 - 03:46: intermediate settings

| variant | settings | tokens | blank (172): wrong / below 0.6 x / off format | next (688): wrong / below 0.6 x of 344 |
|---|---|---|---|---|
| t0 | pad 400, no skeleton | 3.1k / 4.0k | 17 / 5 / 5 | 15 / 2 |
| b3 = s0 | pad 1500 / 3000, no skeleton | 4.3k / 5.7k | 15 / 0 / 0 | 21 / 2 |
| b2 = m0 | pad 400, skeleton 2 % (>= 8k chars) | 5.6k / 6.6k | 16 / 0 / 0 | 24 / 4 (`64/2`, `43/0`, `56/0`, `93/0`) |
| b1 | pad 400, skeleton 6 % | 11.2k | 18 / 0 / 0 | not run |
| v0 | cand42 default | 13.7k | (`pr_q_pt`: 0 below 0.6 x, 0 off format) | 26 / 3 |

- Either a skeleton or a wide margin around the quoted place keeps the blank answers in format; only the
  combination "narrow margin and nothing else" (t0) breaks it.
- Once blank is safe, the advantage on next is gone: m0 24 wrong against v0 26 (9 / 11 discordant), 4 against 3
  below 0.6 x. The 15 of t0 was the low end of the noise or needs exactly the setting that breaks blank.
- **Decision: the pointed-mode defaults stay as they are (cand42).** Pooled over the four settings, 11 of 1376
  next answers (0.8 %) fall below 0.6 x a full-prompt run; that is a property of asking this model this question
  with any context other than the reference's, not of a setting. `scratchpad/dev4/prune.py` (defaults of m0) is
  not used.

Final validation of cand42 as shipped, forced MTP path, from 03:47: `c42_pub_k1.5` (86 books x 6), then
`c42_h2_k5.25` (86 books x [summary + next] at the evaluated load factor); `results/val_c42.log`.

## 2026-12-17 03:47 - 05:54: cand42 as shipped, forced MTP path, 86 books x 6 requests (`c42_pub_k1.5`)

516 requests (86 summaries, 258 next, 172 blank), time scale 1.5 (about 3.5 x the evaluated load), image as shipped.

| | |
|---|---|
| errors / tracebacks / `loopguard: disabled` | 0 / 0 / 0 |
| TTFT / est | p50 0.12, p90 0.66, **max 2.22** (summary 2.22, blank 1.36, next 1.65) |
| TPOT | p50 55 ms, max 184 ms |
| peak GPU memory | 23946 MiB incl. 545 MiB idle |
| guard | 54 guarded rows in 28000 steps |
| summaries | mean 0.3489 vs 0.3490 (ratio 1.000), **0 below 0.6 x**; lowest vs mean reference 0.65 (`136/0`), 0.72 (`73/0`) |
| blank | 0.9804 vs 0.9743, 154 / 172 identical, 0 below 0.6 x (lowest 0.67, 0.75) |
| next | 0.9678 vs 0.9169, 236 / 258 identical, **2 below 0.6 x**: `8/2` (0.095), `48/0` (0.138) |

- Speed, errors, summaries and blank questions meet every condition. The two next misses are the ones known from
  the lab (2 of 258 = 0.78 %). In both, the correct sentence is in the selected prompt right after the quoted
  passage (`8/2`: kept at offset 53217 of 79910 chars; `48/0`: 15069 of 47537); the model picks a distractor that
  lies 700 - 860 characters further on. All four or five full-prompt reference runs answer both correctly.
- By the organizers' per-request rule this local run would not pass (2 requests below 60 %). What I told the user
  when the submission was delegated (01:16) was "submit when 0 requests are below the floor, report with the odds
  otherwise"; the later wording "within 0.8 %" was mine alone. **Not submitted.**

### How often do two full-prompt runs disagree? (offline, the five reference runs, all ordered pairs)

| kind | pairs | below 0.6 x of the other run |
|---|---|---|
| next | 3096 | 3 (0.10 %; all `136/0` in one run) |
| blank | 2064 | 0 |
| summary (no guard in these runs) | 1720 | 4 (0.23 %; `79/0`, a loop) |

Full prompts agree with each other about 8 x more often on next questions than a selected prompt agrees with a
full one (0.8 %). With 95 next-like questions: P(no miss) about 0.91 with full prompts, 0.47 with selection.

### Size threshold: keep the full prompt for the smaller books (`AISC_PRUNE_MIN`, existing switch)

`AISC_PRUNE_MIN` (default 130000 chars) passes shorter prompts unchanged. Raising it keeps both requests of a
small book on the full prompt (shared prefix as in v0.13.0). Work in units of the local solo estimate, 86 books,
summary + one question (A = cand42 = 2149 s, v0.13.0 = 9418 s = 4.38 A; v0.13.0 needed about 1.4 x, so the edge
is near 3.1 A):

| threshold (chars) | books on the full prompt | largest full prompt | work / A |
|---|---|---|---|
| 350000 | 13 / 86 (15 %) | 83k tokens | 1.16 |
| 400000 | 26 (30 %) | 96k | 1.38 |
| 450000 | 34 (40 %) | 103k | 1.54 |
| 500000 | 38 (44 %) | 125k | 1.64 |
| 550000 | 47 (55 %) | 136k | 1.91 |
| 600000 | 52 (60 %) | 136k | 2.08 |

Expected P(no next miss in 95): 0.57 (30 %), 0.61 (40 %), 0.70 (60 %). The price is SLO margin, so it is only
worth it if the measured TTFT margin stays wide. `c42_h2_k5.25` was stopped after 25 min (kept as
`c42_h2_k5.25_stopped`); from 05:59: `c42_min600_h2_k4` = cand42 + `-e AISC_PRUNE_MIN=600000`, forced MTP path,
86 books x [summary + next], time scale 4 (1.3 x the evaluated load); `results/val_c43.log`.

### 05:59 - 07:42: `c42_min600_h2_k4` (cand42 + `AISC_PRUNE_MIN=600000`, 1.3 x the evaluated load) - rejected

| | |
|---|---|
| errors / tracebacks | 0 / 0 |
| TTFT / est | p50 2.37, p90 10.45, **max 12.82**; share within 5 x: 63 %, within 10 x: 88 % |
| by group | 60 selected requests (books > 150k tokens): median 0.36, max 2.49; 112 full-prompt requests: median 6.41, max 12.82 |
| TPOT | p50 76 ms, max 197 ms |
| summaries | 0.3550 vs 0.3490, 0 below 0.6 x (lowest 0.61, `112/0`) |
| next | 83 / 86 identical to `c37_h2_emul_k2.9`; 2 below 0.6 x: `56/0` (selected, the known one) and **`48/0` (full prompt)**; `49/0` flipped the other way (full prompt) |

- The work estimate (2.08 A x 1.3 = 2.7 A, "below the edge of 3.1 A") was too optimistic: the full-prompt books
  queue far past the limit, exactly as in v0.13.0.
- The accuracy argument did not hold either: of the 52 questions answered from the full prompt, 2 differ from
  the full-prompt answer of cand37 and one of them is below the floor. The 0.1 % measured between c10 / c11
  runs (same engine, same loads) is not what separates two different runs of a full prompt in general; a
  near-tie question flips with any change of batching. Next-like questions carry about 1 % per-request risk
  with or without selection.
- **Decision: no size threshold; cand42 stays the candidate.** `c42_h2_k5.25` restarted at 07:45
  (`results/val_c42b.log`, ~10:10).

## 2026-12-17 07:45 - 09:52: cand42 as shipped at the evaluated load (`c42_h2_k5.25`)

172 requests (86 books x [summary + next]), forced MTP path, time scale 5.25.

| | |
|---|---|
| errors / tracebacks / `loopguard: disabled` | 0 / 0 / 0 |
| TTFT / est | p50 0.15, p90 0.33, **max 0.76** |
| TPOT | p50 26 ms, max 111 ms |
| guard | 90 guarded rows in 34000 steps |
| summaries | 0.3521 vs 0.3490 (ratio 1.009), 0 below 0.6 x (lowest 0.73 `136/0`, 0.80 `114/0`) |
| next | 0.9906 vs 0.9396, 78 / 86 identical, **1 below 0.6 x: `56/0`** (the reproducible one) |

Speed has a very wide margin at the evaluated load. One request below the floor -> the run as measured would not
pass; not submitted, the user has been asked.

## 2026-12-17 09:55: where the wrong next answers come from, and a rule against it (`scratchpad/dev5/prune.py`)

Position of the wrongly chosen sentence relative to the end of the quoted passage in the book (lab runs, 688
next questions each; "all distractors" = where the generator put the 2044 wrong options):

| chars after the passage | < -3000 | -3000..0 | 0..800 | 800..1600 | 1600..3000 | > 3000 |
|---|---|---|---|---|---|---|
| all distractors | 422 | 690 | 108 | 149 | 268 | 407 |
| v0 (shipped), 26 wrong | 0 | 7 | 2 | 9 | 2 | 5 |
| s0, 21 wrong | 0 | 8 | 2 | 5 | 3 | 3 |
| m0, 24 wrong | 0 | 7 | 0 | 8 | 2 | 7 |
| t0, 15 wrong | 0 | 6 | 2 | 5 | 1 | 1 |

- The model is never lured by a sentence far before the passage and mostly by one shortly after it (800 - 1600
  chars after: 6 % of such options are chosen, 4 x the base rate). All three requests below the floor with the
  shipped setting (`8/2` +697, `48/0` +858, `56/0` +1318) are of this kind: the passage, the correct sentence, and
  the distractor a paragraph later, all in the kept window. The selection keeps the surroundings of every place
  the task quotes, i.e. also of each distractor, and with a 6 % skeleton a distractor 50k chars later ends up a
  few thousand chars behind the passage.
- New rule (`AISC_PRUNE_QCLIP=3000`): the main quoted place = the strong quote (weight >= 5) that the task text
  quotes first. Other quoted places within 3000 chars of it are not kept, and the text from the first of them
  (whole sentences) to 3000 chars is left out of everything, skeleton included; the passage and the sentence
  after it always stay. `AISC_PRUNE_QTOP=1` additionally keeps only the main place.
- Offline (`dev5/off5.py`): with QCLIP=0 all 946 prompts are byte-identical to the shipped rule; with QCLIP=3000
  the 86 summaries and 172 blank prompts are unchanged (one quoted place), 592 of 688 next prompts change; the
  passage and the correct sentence directly after it are present in 688 / 688; of 1202 distractors within 3000
  chars 71 remain (merged with the passage or repeated elsewhere), of 862 farther ones 814.
- Two bugs found by the offline check before any GPU time: taking the heaviest place as "main" picked a
  distractor in ~10 % of the questions (the passage was cut instead), and a stray match of the task's
  introduction ("in the book and") can be the earliest place -> the main place must be a strong quote.
- Lab from 09:59: `p2` (QCLIP=3000), `p1` (QCLIP=3000, QTOP=1); `results/qlab5.log`.

### 09:59 - 10:58: `p2` (QCLIP=3000) on 688 next questions - no gain, rejected

| variant | wrong | below 0.6 x of a full-prompt run (of 344) |
|---|---|---|
| v0 (shipped) | 26 | 3 (`8/2`, `48/0`, n1b0 `56/0`) |
| p2 | 25 | 3 (`32/1`, `87/1`, n1b0 `48/0`) |

- 16 questions are wrong under both rules, 10 were repaired (among them all three old misses), 9 are newly
  wrong. In 6 of the 16 and in 5 of the 9 the chosen sentence is **not in the prompt at all**: the model does
  not look the answer up and get lured by what it sees; on a few percent of the questions it is simply close to
  a tie, and any change of the context moves the decision. The position statistics above described where the
  generator's distractors are plausible, not a cause.
- `p1` (QTOP=1) stopped after a few minutes; no selection rule is going to remove this (seven variants, all
  21 - 26 wrong and 2 - 4 below the floor, except t0 which breaks blank). `dev5/prune.py` is not used.
- Next: is the tie visible? `qlab/lab_lp.py` records the probabilities of the first generated token (the option
  letter) under the shipped selection (`v0lp` 688 next, `v0lpb` 172 blank; `results/qlab6.log`). If a small
  margin marks the questions that go wrong, a uniform rule "answer from the selected prompt; when the first
  token is a near tie, answer from the full prompt instead" would remove most of the risk at a small cost.

## 2026-12-17 11:01 - 12:03: the near tie is visible in the first token (`v0lp`, `v0lpb`; `qlab/lab_lp.py`)

Shipped selection, 688 next + 172 blank questions, `logprobs=5` on the lab client. The run reproduces `v0`
exactly (26 wrong, the same 3 below 0.6 x). Gap = probability of the most likely first token minus the second.

| gap below | questions flagged | wrong answers among them (of 26) | below 0.6 x among them (of 3) |
|---|---|---|---|
| 0.1 | 8 (1.2 %) | 5 | 1 |
| 0.2 | 24 (3.5 %) | 9 | 3 |
| 0.3 | 29 (4.2 %) | 12 | 3 |
| 0.4 | 41 (6.0 %) | 16 | 3 |
| 0.6 | 65 (9.4 %) | 19 | 3 |

- The three answers below the floor have gaps 0.06 (`56/0`), 0.11 (`48/0`), 0.12 (`8/2`).
- Blank answers always start with "The answer is": first-token gap near 1, nothing flagged below 0.5.
- On the flagged questions the four full-prompt reference runs never disagree with each other.

## 2026-12-17 12:07 - 13:10: second look (`aisc_patches/recheck.py`, `AISC_RECHECK=0.4`), lab run `r4`

Rule: a request that the selection treats as pointed is started from the selected prompt with `logprobs=2`
added internally. If the gap of its first generated token is below 0.4, the response is generated from the
complete original prompt and that generation is sent; the first pass is left to finish and is dropped (no abort
through the engine). At most 2 + 10 % of the pointed requests may take the second look. Client-visible output is
always one unmodified generation; log-probabilities go out only if the client asked for them.

Implementation: `prune.py` hands `recheck.remember()` the tokenized selection and a closure that tokenizes the
original prompt; `recheck.py` wraps `AsyncLLM.generate` in the API-server process, looks the request up by a
signature of its token ids, and holds back outputs until the first one that carries a token (with
`AISC_FIRST_CHUNK=8` that is the first chunk anyway). Errors inside the wrapper switch it off and requests are
served from the selection as before.

`r4`: server = cand42 with the development package mounted, forced MTP path; the client sends the 344 original
next prompts of n3b2 + n1b0 (6 at a time).

| | v0 (cand42) on the same 344 | r4 |
|---|---|---|
| wrong | 12 | 16 |
| below 0.6 x of a full-prompt run | 3 | **0** |
| second looks | - | 20 (5.8 %), gaps 0.05 - 0.37 |
| errors / tracebacks | 0 | 0 / 0 |

- All 20 second-look answers have **exactly the score of the full-prompt references** (12 answers changed
  against v0: the 3 misses repaired, 8 answers now wrong in the same way as the baseline, 1 noise).
- The gap moves by about 0.1 between runs (`56/0`: 0.06 in the lab, 0.18 here), so the margin stays at 0.4.
- Latency in this saturated closed loop: 13 of 20 second looks within 1.7 x the solo estimate of the full
  prompt, but 5 between 4.6 x and 11.6 x: a full prompt is a long job for the deadline order (S = 12). To be
  measured at realistic load before anything is changed in the scheduler.

cand43 = cand42 + `recheck.py` + `AISC_RECHECK_DEFAULT=0.4` (sha256:41f82e99a08a...). Validation chain from 13:11
(`results/val_c43b.log`): `c43_h2_k2.9` (forced MTP, 1.8 x load), `c43_def_pub_k1` (own start path),
`c43_pub_k1.5` (86 books x 6, 3.5 x load).

### `c43_h2_k2.9` (12-17 13:11 - 14:30): accuracy solved, second looks too late under load

86 books x (summary + 1 next), forced MTP path, time scale 2.9 (1.8 x the evaluation load). 0 errors, 0 server
exceptions, 8 second looks (gaps 0.00 - 0.37).

| | cand41 `c41_h2_k2.9` | cand43 |
|---|---|---|
| requests below 0.6 x | (1 - 2 per validation with cand42) | **0** (summary mean ratio 1.004, next 1.019) |
| TTFT / est p50 / p90 / max | 0.37 / 1.11 / 1.90 | 0.65 / 2.16 / **10.08** |
| summaries max | 1.90 | 4.68 |

TTFT / est of the 8 second looks: 0.84, 1.13, 1.33, 1.83, 2.48, 3.61, 5.78, **10.08** (`49/0`: 145k tokens,
1116 s). Cause, from the server log ("KV fetch: 1 waiting to start" for the whole wait): the complete prompt
shares its first block with the selections of the same book, so it gets a host-store hit and is queued as an
async KV load. Such a request starts only when the whole prompt fits beside everything running, and the scan
moves on to the ordinary queue when it does not - every smaller request that arrives meanwhile goes first. The
deadline order was not involved (gate on only 20 times). The remaining steps of the chain were stopped.

cand44 = cand43 + two changes for the second pass only (`recheck.py`, `edf.py`):
- its own `cache_salt` -> no prefix hit, an ordinary request in arrival order;
- `extra_args["aisc_edf_s"] = 2` (`AISC_RECHECK_EDF_S`) -> above the gate its deadline is first arrival +
  2 x solo of the complete prompt instead of 12 x, which was past the limit.
sha256:25d5068538e1... Validation from 14:36 (`results/val_c44.log`): `c44_h2_k2.9`, `c44_def_pub_k1`.

### `c44_h2_k2.9` (14:36 - 15:59): second looks on time, everything else late; one second look flips

Same run as `c43_h2_k2.9`, cand44. 0 errors, 0 exceptions, no request in the KV-load queue.

| | cand41 | cand43 | cand44 |
|---|---|---|---|
| second looks TTFT / est max | - | 10.08 | **3.13** (0.83 - 3.13) |
| all requests p50 / p90 / max | 0.37 / 1.11 / 1.90 | 0.65 / 2.16 / 10.08 | 0.54 / 2.56 / 5.72 |
| summaries p50 / max | - / 1.90 | 0.88 / 4.68 | 1.16 / **5.72** |
| below 0.6 x | | 0 | **1** (`48/0`) |

- **Prefill is serial.** `--max-num-batched-tokens 2176` is one chunk per step and the request first in the
  running list takes it, so every request that arrives while a complete prompt prefills (49 - 330 s for these
  eight) waits for all of it: 19 % of the requests above 2 x. This does not go away at the evaluation load: a
  request of a 73k-token book (est 39 s) that arrives early in the prefill of a 255k-token second look (290 s)
  is at 7 x whatever the load. cand44 is therefore not a candidate, and no k = 5.25 run was made.
- `48/0` (n1b0): the selection answered A (first token 0.64 / 0.27, gap 0.37, the answer of every full-prompt
  run and of the cand43 second look); the second look of this run answered D. 7 of the 8 second looks have the
  scores of cand43's. A full prompt is not immune to a near tie either: a second look in the 0.3 - 0.4 band
  replaces a selection answer that agreed with the full-prompt runs in all 12 flagged cases of the 688-question
  table (0 misses in 0.2 - 0.4) by another draw.

cand45 = cand44 + (sha256:c2c4d96ae431...)
- `AISC_RECHECK_DEFAULT=0.3` (4.2 % of the next questions instead of 6.0 %; the three known misses have gaps
  0.06 - 0.18 over all runs);
- `edf.py`, step sharing: while a second look prefills and another request prefills behind it (or, as a probe
  every 5th step, waits), `scheduler_config.long_prefill_token_threshold` is set to one block (1088) for that
  step, so the second request gets the other half of the step; restored otherwise;
- `edf.py`, queue: a waiting second look stays behind the other waiting requests until its own deadline
  (first arrival + `AISC_RECHECK_EDF_S` = 1 x scale x units of the complete prompt), then goes ahead of the
  cold books.
Validation from 16:06 (`results/val_c45.log`): `c45_h2_k2.9`, `c45_def_pub_k1`.

### `c45_h2_k2.9` (16:06 - 17:27): cand45 at 1.8 x the evaluation load

0 errors, 0 exceptions, 6 second looks (tau 0.3; the two of cand44 with gaps 0.37 are gone, among them the 255k
book and the `48/0` flip), step sharing used on > 100 steps (57 probes, 3 admissions on a probe).

| | cand41 | cand44 | cand45 |
|---|---|---|---|
| all requests p50 / p90 / max | 0.37 / 1.11 / 1.90 | 0.54 / 2.56 / 5.72 | 0.48 / 2.71 / **3.89** |
| summaries p50 / max | - / 1.90 | 1.16 / 5.72 | 1.06 / 3.89 |
| second looks | - | 0.83 - 3.13 | 1.10 - 2.71 |
| TPOT max (ms) / worst vs solo | 174 / - | 198 / 3.5 x | **371** / 5.1 x (`next/36/0`, 31 tokens; 290 for a 13-token answer) |
| below 0.6 x (lowest reference) | 1 (`56/0`) | 1 (`48/0`) | **0** |

- TTFT: everything within 4 x at 1.8 x load (limit 5 - 8 x in these units); the price of the second looks is
  still about 2 x on the worst summary.
- TPOT: sharing puts prefill on more steps (as `--long-prefill-token-threshold 1088` did on 12-14: 465 ms).
  Short answers only; 5.1 x the local solo value against a limit of 10 x the (slower, no MTP) baseline.
- Accuracy, counted against every single reference instead of the lowest one: summary `136/0` scores
  0.175 - 0.243 over six selected-prompt runs (463 - 646 output tokens) and 0.215 - 0.342 over the five
  full-prompt references (596 - 1200 tokens; the gold summary is 9400 characters, so the score follows the
  output length). Pairwise it is below 0.6 x in 20 % of the (run, reference) pairs: 0.6 here, 0.4 in c44,
  0.2 in c40, 0 in c41 - c43. Two full-prompt references are themselves at 0.63 x of each other. This item
  alone is worth about 0.8 on the probability of a clean run, for cand42 as well.

Next: `c45_def_pub_k1` (own start path), then `c45_h2_k5.25` (evaluation load, `results/val_c45b.log`).

### Q&A, organizers 12-17 17:47 - 17:51 KST (replies to comments 39 - 42)

- Smaller fixed `--max-model-len` / context range of the final check: "세부 테스트 조건은 비공개" (no answer).
- "Weight" = every parameter of the checkpoint. Mathematically equivalent BF16 -> BF16 transforms (norm folding,
  orthogonal transforms): **not allowed**. Changing BF16 values before lossless compression: not allowed.
- Pre-layer-0 selection: placing selected blocks in another order: **allowed**; inserting a selected block
  twice: **allowed**.
- Sparse attention ("추론 시 Attention 연산에 필요한 KV 토큰을 동적으로 선별하고 선택된 토큰에 대해서만
  Attention 연산"), weights and structure unchanged: **allowed**.
- Still open: comment 35 (other valid scores if the best one cannot be reproduced). Leaderboard file
  regenerated 17:18 KST: 30 teams, ours not on it.

### `c45_def_pub_k1` (17:29 - 17:43) and `c45_h2_k5.25` (17:44 - 19:53, evaluation load, **MTP off**)

- `c45_def_pub_k1` (own start path, MTP off, 10 books x 6 at the real rate): 0 errors, 0 exceptions, 2 second
  looks, TTFT / est max 4.51, TPOT max 223 ms.
- `c45_h2_k5.25`: the forced MTP trial did not fit this time (another process held 0.58 GiB more of the card
  at start-up: usable 21.67 GiB, "starting without MTP"), so this is the no-MTP path at the evaluation load.
  0 errors, 0 exceptions, **0 below 0.6 x** (against the lowest and the mean reference; `136/0` at 0.65),
  6 second looks at 0.90 - 1.48 x.

| | cand42 `c42_h2_k5.25` (MTP on) | cand45 (MTP off) |
|---|---|---|
| TTFT / est p50 / p90 / max | 0.15 / 0.33 / 0.76 | 0.22 / 0.95 / 2.73 |
| TPOT p50 / max | - / 111 ms | 55 / **556 ms** (7.7 x the 72 ms solo step) |

TPOT: `next/55/0` 556 ms (59 tokens), `next/65/0` 548 (24), `next/1/0` 462 (48) - short answers whose whole
decode fell into the prefill of a second look: with the cadence of the image (a chunk on every 2nd step with
MTP, every 3rd without) each of their steps or every other one carries a 1088-token chunk at up to 200k tokens
of context (about 1.8 s). The limit is 10 x the baseline's TPOT, i.e. roughly 600 - 720 ms in these units:
too close.

cand46 = cand45 + one rule in the same wrapper (`edf.py`, sha256:569e99629a7a...): while a second look
prefills and any request decodes, the per-request chunk cap (1088) is on and `local_prefill_interval` is 8
(`AISC_RECHECK_PSI`) instead of 2 / 3; both are restored as soon as no second look prefills. Expected: a short
answer meets at most one chunk per 8 steps (about 160 ms with MTP, 280 ms without, at 200k tokens of context),
the second look loses about half its speed while something decodes.
Validation from 19:56 (`results/val_c46.log`): `c46_h2_k2.9` (forced MTP), `c46_def_pub_k1`.

### `c46_h2_k2.9` (19:56 - 21:19): TPOT fixed, TTFT worse

0 errors, 0 exceptions, 0 below 0.6 x, MTP on, 6 second looks.

| | cand45 | cand46 |
|---|---|---|
| TPOT max | 371 ms (5.1 x) | **174 ms** (3.1 x, summaries only) |
| TTFT / est p50 / p90 / max | 0.48 / 2.71 / 3.89 | 0.59 / 3.24 / **5.60** |
| summaries p50 / max | 1.06 / 3.89 | 1.34 / 5.60 |
| second looks | 1.10 - 2.71 | 1.12 - 3.40 |

The interval is a property of the step, so with it at 8 every other request's prefill also got one chunk per
8 steps while a second look and a decode coincided.

cand47 (sha256:0690130a6f9b...) = the pacing per request instead: the interval of the image stays (2 / 3); a
second look that received a chunk while something decodes is skipped by the scheduler for the next
`AISC_RECHECK_PSI` - 1 = 7 steps through `request.next_decode_eligible_step` (upstream's per-request skip in
the running loop; the async scheduler writes it only for decoding requests), reset as soon as nothing decodes.
The 1088-token cap is on only on steps where a second look is eligible. Other requests prefill on the steps in
between with the whole budget. Validation from 21:22 (`results/val_c47.log`): `c47_h2_k2.9`.

### `c47_h2_k2.9` (21:22 - 22:45) and the choice for the 12-17 slot

cand47: 0 errors, 0 exceptions, 0 below 0.6 x of the lowest reference (`136/0` at 0.58 x of the mean one),
36+ paced chunks. TPOT max 168 ms, but TTFT / est max **5.66** (summaries 5.66, second looks 1.13 - 5.08):
a paced second look holds its part of the KV pool for longer and the others wait for the room instead of for
the prefill. Not better than cand46.

| 1.8 x load, MTP on | cand45 | cand46 | cand47 |
|---|---|---|---|
| TTFT / est max (limit about 5 - 8) | **3.89** | 5.60 | 5.66 |
| TPOT max, vs 72 ms solo (limit 10 x the baseline) | 371 ms, 5.1 x | 174 ms, 3.1 x | 168 ms, 3.0 x |
| below 0.6 x / errors / exceptions | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| also validated | own start path, evaluation load (MTP off: 2.73, 556 ms) | - | - |

**Submitted: cand45 as v0.14.0** (user, 12-17 21:40: submit before midnight in any case). Reasons: it is the
only candidate that stays inside both limits at 1.8 x the evaluation load (cand46 / cand47 are past the lower
TTFT bound there), and the only one measured at the evaluation load and on its own start path. Its known weak
point is the TPOT of a short answer that decodes during the prefill of a second look (0.5 of the limit with
MTP, 0.8 without, in local units; a chunk step is relatively cheaper on the A100). `edf.py` in the repository
is cand45's; the pacing variants are not kept (cand46: interval 8 for the step, cand47: per request).

Build: the cand42 arguments plus `--build-arg AISC_RECHECK_DEFAULT=0.3` (image sha256:c2c4d96ae431...).
Not covered by a Q&A answer: answering a near-tie request a second time from the complete prompt (one
unmodified generation is sent). Known open risks: summary `136/0` (score follows output length, about 20 % of
the (run, reference) pairs below 0.6 x for selected and for full prompts alike), near ties on full prompts.

**v0.14.0 pushed 2026-12-17 22:47 KST**: image sha256:c2c4d96ae431... (cand45), manifest digest
sha256:d178d319c11a0957cff42703d601f7039a1aa2022553739020b3aba39ee15420 (single platform, docker v2, 45 layers),
release v0.14.0 created by the workflow at 22:47:23 KST, repository commit f730b31.

## 2026-12-17 23:42 - 12-18 00:09: a mid-size second look instead of the complete prompt? No. (`qlab8`)

Server cand45 without selection and without recheck (forced MTP); the client sends, for the 21 flagged
questions (first-token gap < 0.4 in `v0lp`) that have full-prompt references, a pointed selection with a
larger skeleton.

| second-look prompt | mean tokens | below 0.6 x of the full-prompt runs | same score as every reference |
|---|---|---|---|
| selection as shipped (`v0lp`, first pass) | 13.7k | 3 (`8/2`, `48/0`, `56/0`) | - |
| skeleton 33 % (`m33`) | 51k | 2 (`87/1`, `49/0`) | 10 of 21 |
| skeleton 50 % (`m50`) | 75k | 3 (`8/2`, `48/0` n1b0, `49/0`) | 9 of 21 |
| complete prompt (`r4`, c43 - c47) | 100 - 255k | 0 in r4 (20 second looks), 1 flip in c44 | 20 of 20 |

A larger part of the book does not converge to the full-prompt answer: 11 (m33) and 10 (m50) of the 21 answers
differ from the shipped selection's, in both directions. On a near tie only the reference's own context
reproduces the reference's answer; the second look stays the complete prompt. Not adopted.

Running since 00:10: `c45m_h2_k5.25` (the submitted image at the evaluation load with MTP on;
`results/val_c45m.log`), the reference for reading the result mail.

### 12-18 00:43: cand48 (prepared, not validated yet)

cand48 (sha256:762480db1f1d...) = cand45 + one rule in the `edf.py` wrapper: while any running request is
within its first `AISC_RECHECK_YOUNG` = 64 output tokens, a prefilling second look takes no chunk
(`request.next_decode_eligible_step`, renewed step by step; at most `AISC_RECHECK_HOLD` = 200 steps in a
row). Unlike cand46 / cand47 the second look is not slowed for the whole time something decodes - only for
the few seconds a short answer needs, or a long one needs to get past 64 tokens - so the KV room is not held
longer. Target: TPOT of short answers back to cand42's level (110 - 190 ms) with cand45's TTFT.
Queued after `c45m_h2_k5.25`: `c48_h2_k2.9`, `c48_h2_k5.25`, `c48_def_pub_k1` (`results/val_c48.log`).

## 2026-12-18 01:28: v0.14.0 result mail — evaluation failed on per-request accuracy only

Mail (pasted by the user 01:28 KST): status failed, **0.058 req/s**, no score recorded. "Only about 30 % of the
requests passed the per-request accuracy criterion (score >= 0.6 x the reference score); all requests completed
within the time limit without errors or delay problems. The scores of the answers themselves are markedly lower
especially in the high-load stages, so the cause is the accuracy of the model itself."

Reading (facts first, then my inference):

- Latency and errors passed for the first time: with prompt selection the server keeps up with the arrivals. 0.058
  req/s against 0.0415 (v0.13.0, full prompts, 54 % SLO) is then the arrival-bound rate: N ≈ 190 requests in ≈ 3300 s,
  which agrees with the "total work ≲ 3200 s" target fitted on the v0.13.0 mail.
- Accuracy: local validation of the same image had 0 requests below the floor on the public sample tasks at every
  load, the evaluation 70 %. The organizers' sample file states the reason on its first lines
  (`2627/client/sample_workloads.py`): "This workload is a sample. The questions generated here only illustrate the
  workload format. The actual evaluation does not consider using these multiple-choice questions as they are." The
  note names the multiple-choice questions, not the summary. **Every accuracy validation so far ran on tasks the
  evaluation does not use**, and the selection (33 % skeleton, 6 % for "pointed" tasks) was tuned on exactly them.
- "Lower especially in the high-load stages": the hidden client has several stages (`STAGE`, `RATE_RPS` in
  `bench.py`; `summary.json` holds "stage aggregates"). My inference: the high-rate stages carry the many short
  questions per book (cheap behind a prefix cache, which is what makes a high rate possible), the low-rate ones the
  summaries; the 30 % that passed would then be mostly summaries. A load-dependent defect of the server is the
  alternative reading; against it: `c45_def_pub_k1` (public client, real rate = 3.5 x the load on this card) and the
  two emulations had no request below the floor.
- Not separable from one number: whether the summaries passed under selection.

Consequences:

1. Prompt selection for anything but a whole-document summary is unusable: the unknown questions need places that
   a selection cannot be shown to keep. Sparse attention inside the model (allowed since 12-17) was measured on
   12-16: 4 - 12 % error of the attention output per layer at a third of the tokens, windowed runs 2 - 10 % of the
   sample requests below the floor - not a safe replacement either.
2. Complete prompts pass the accuracy criteria (v0.13.0) but the exact server is ~1.4 x short of the load, and the
   12-16 analysis found no exact lever of that size (prefill at ~50 % of the card's peak, decode-only steps bound
   by the KV pool).
3. No candidate is predicted to pass. Submissions stay possible until 2027-01-02 (the public leaderboard closes
   12-20), so the mails can be used to learn what the hidden tasks tolerate.

**cand49** (sha256:7dd7a995…, built 02:20) = cand45 with `AISC_PRUNE_ONLY=sum` and `AISC_RECHECK=0`; `edf.py` is
the v0.14.0 file again (the cand48 variant is kept in scratchpad `edf_cand48.py`, never validated). The selection
is applied only when the task text is a plain request for a summary of the whole document (`is_summary_task`:
<= 240 characters, starts with "Summarize ..." / "Write a summary ...", no quote, no blank, no question mark, names no
part / person / aspect); every other request is passed complete. Text check on all 86 books (516 requests):
86 / 86 summaries selected, byte-identical to cand45's selection; 258 next + 172 blank untouched.
What it can show in an evaluation: accuracy pass % = whether summaries survive the selection (all other requests
are exact as in v0.13.0); SLO pass % = how much of the 1.4 x gap the summaries account for. Expected work per book:
one complete prefill for the questions plus ~0.2 of one for the summary's selection, the summary decodes on a third
of the KV room -> my estimate is a better SLO share than v0.13.0's 54 % but not 100 %.
Queued behind `c45m_h2_k5.25`: `c49_def_pub_k1`, `c49_h2_k5.25` (`results/val_c49.log`). The cand48 chain was
stopped (second look is unused without pointed selections).

## 2026-12-18 01:50 - 02:05: other InfiniteBench tasks (text check), summary selection as a prefix (cand50 / cand51)

User (≈01:55, verbatim): "자 무조건 통과율에 신경써 성능 낮추더라도 ㄱㄱ" (answer to my question whether to push cand49 as
v0.15.0 after validation), then pasted the rules page asking why we cannot pass. The rules page says the sample
scenario "uses a subset of tasks from InfiniteBench" and that sample scores may differ from the private scenarios.

**Other InfiniteBench tasks** (public dataset, same revision, downloaded to `data_ib/`, 11 task files; prompts built
in the sample's layout; `scratchpad/ib_survive.py`, 40 rows per task, v0.14.0 selection settings):
longbook QA / choice (351 / 229 questions over ~60 / ~50 novels, several questions per book, e.g. "How many children
does Debbie have?") are not "pointed" (2 of 40), so only the 33 % skeleton is read; dialogue (character behind
$$MASK$$): 35 %; kv / passkey / number retrieval: pointed, 8 - 18 % kept, the answer string stays; code debug 33 %,
code run 58 %; math tasks are below the size threshold (untouched). A text check cannot score QA, but a question
about one fact of a novel answered from a third of the book is the plainest way to get "30 % pass": if the hidden
stages are of this family (book + several questions), any selection fails them. This fits the mail; it is not
proven. Consequence unchanged: complete prompts for everything that is not a plain summary.

**Summary selection as a prefix** (`AISC_PRUNE_MODE=pre`): for a plain summary task keep the beginning of the body up
to the budget (plus the usual verbatim prompt end) instead of the salience skeleton. The kept text is then a prefix
of the complete prompt (>= 96 % of it is a common prefix on all 86 books), so the summary's prefill is the first part
of the prefill that the same book's complete-prompt requests need anyway: no extra work, and the summary decodes on
a third / half of the book's KV room. Cost to measure: the summary no longer sees the rest of the book.
Rough work per run (my estimate, v0.13.0 = 4580 s, pass needs ≲ 3200 - 3300 s): skeleton hybrid (cand49) ≈ 3900 s,
prefix hybrid ≈ 3300 - 3550 s if every summarized book also gets complete-prompt questions; both far lower if not.

- cand50 (sha256:dc4ac18a…) = cand49 with `AISC_PRUNE_MODE=pre`, ratio 0.33
- cand51 (sha256:99881722…) = same, ratio 0.5

Queue: `c45m_h2_k5.25` (running) -> `c49_def_pub_k1`, `c49_h2_k5.25` (`val_c49.log`) -> `c50_h2_k5.25`,
`c51s_k2.9` (86 summaries only) (`val_c50.log`). Decision data: summaries below the floor / mean ratio per variant,
TTFT/est and TPOT against `c37_h2_rate_k5.25`.

## 2026-12-18 02:05 - 02:15: wider validation set (InfiniteBench book QA + multiple choice), literature survey started

User (verbatim): "논문 싹다 뒤져서 최근 논문들 인용 많이 된것들 보고 ... 싹다 적용시켜봐", "시간이 없다 획기적으로 넣어서 다음엔
무조건 통과해야돼". Three survey agents run in the background (query-aware selection with the model's own layers /
sparse attention; exact serving speed-ups and KV compression; measured accuracy of training-free prompt compression).

`scratchpad/ib_build.py` -> `scratchpad/reqs_ib_qamc.pkl`: 24 novels of 74k - 223k tokens (median 137k, 3.29 M in all)
from `longbook_qa_eng` / `longbook_choice_eng`, per book up to 4 free-answer questions and 3 multiple-choice
questions (76 + 47 requests), prompt layout of the sample (system text, "Read the following book ...", the question
after the book, "Keep your answer within 128 tokens."). `scratchpad/ib_lab.py` sends them book by book with the
complete prompt or a client-side selection and compares with the complete-prompt runs (share below 0.6 x, mean).
Queued after `val_c49`: `full_a`, `full_b` (two exact runs: how many requests fall below 0.6 x between exact runs
on such questions), `v14` (v0.14.0 selection: does it reproduce "30 % pass"?); then `val_c50`.
This set is still my guess at the hidden tasks, but it is a second, independent task family.

## 2026-12-18 02:12: literature survey 1 (query-aware selection with the model's own layers, sparse attention) — report of a research agent, numbers as the agent read them, not re-checked by me

Model facts checked locally (`models/Qwen3.5-9B/config.json`): 32 layers, every 4th is full attention (8 FA layers,
16 heads / 4 KV heads x 256), the other 24 are linear attention (gated delta, recurrent state); 1 MTP layer.

- Hybrid-specific: on Qwen3.5-4B (8 FA of 32 layers) the FA layers are 46 % of dense prefill time at 128k and 63 % at
  256k (same as my 60 % at 130k) -> attention-only methods cap at ~1.3 - 1.75 x. "SuffixReplay" (arXiv 2609.33477):
  the recurrent state can be rebuilt from the last 128 tokens of true layer inputs with ~100 % of full-prefill
  quality on Qwen3.5-4B -> long-range information flows through the FA layers only.
- GemFilter family (arXiv 2409.17422; EHPC 2501.12959; QRHead 2506.09944): layers 0..r (r ≈ 40 - 60 % of depth) over
  the full prompt, keep the tokens the last token attends to, re-run from layer 0. At 1 - 4 % kept on InfiniteBench
  (Llama-3.1-8B, via PromptDistill 2503.23274): En.MC 67.3 -> 36.7 - 44.5, En.QA 14.9 -> 11.8 - 12.1, En.Sum 18.9 -> 15.7 -
  18.1. Nothing measured at 50 - 70 % kept. The selection is per question, so the second pass is not shared between
  the questions of one book.
- Block-sparse attention on the FA layers: "Coarse Semantic Blocks" (arXiv 2611.04313, tested on Qwen3.5-4B):
  whole-model prefill 1.34 x at 128k, 1.75 x at 256k; RULER 84.7 -> 82.7, LongBench-v2 55.7 -> 54.5. SALE (2505.24179,
  4-bit score estimate): En.QA 15.1 -> 13.2, En.MC 67.3 -> 66.4. Star Attention (2411.17116): InfiniteBench 48.1 -> 46.5.
- My reading: every lossy method in the literature loses 1 - 3 points on average at its best setting, i.e. it
  changes the answer of several per cent of the requests. Under "every request >= 0.6 x baseline" with 100+ requests
  that is a failed run unless the criterion tolerates changed answers - which `iblab` (`full_a` vs `full_b`, `v14`)
  measures. No method here is exact; none gives 1.4 x on the question requests without that risk.

## 2026-12-18 02:20: literature survey 2 (exact serving speed-ups) — report of a research agent, mostly abstract-level, not re-checked by me

Nothing exact was found that cuts the quadratic prefill work itself; the exact items act on the KV-pool bottleneck
(long generations blocking the next document's prefill = our decode-only time).

| item | source | what it would buy here | state here |
|---|---|---|---|
| layer-wise prefill, each layer's KV streamed to host (LayerKV) | arXiv 2410.00428 | a prefill needs ~one FA layer of KV in the pool (0.3 GB for 130k tokens instead of 2.4 GB) | not built; large change of the runner |
| drafting from the prompt, verified by the model (prompt lookup, LLMA 2304.04487, CopySpec 2502.08923, vLLM 0.34 suffix decoding) | - | fewer decode steps for copying outputs; vLLM's own figure for long context at concurrency 3 is 1.04 x | not tried; summaries copy little |
| prefill / decode multiplexed on one GPU (Nexus 2507.06608, MuxWise 2504.14489, semi-PD 2504.19867) | - | decode (bandwidth-bound) beside prefill (compute-bound): 1.3 - 2.2 x goodput reported at short prompts | not built; two concurrent forward passes in vLLM |
| attention kernel headroom on A100 | FlashAttention-2 2307.08691: 50 - 73 % of peak | at most ~1.2 x on a 130k prefill if we are at 50 % | several kernels tried 12-05..12-09, +5 - 19 % per call |
| lossless KV compression in the pool (LoomKV 2611.32954, SplitZip 2605.01708) | - | FP8 at 0.85 - 0.87 of raw: 310k -> ~360k tokens, still two books | not built |
| CPU attention over host KV (SplitVerify 2611.39543, NEO, FastDecode) | A100 + 96 cores: 28.7 tok/s at 128k BF16 KV vs 88 on GPU | decoding requests leave the pool | **built 12-16** (`cpuattn.c/.py`, `AISC_CPUATTN`): exact, no gain on this machine's 18 threads (summary TPOT 227 - 348 ms), projection for 64 cores: decode-only 1350 -> 400 - 500 s; cannot be validated here |
| skip last-layer work for non-final prompt positions | - | ~1/8 of the FA part | in the image since cand6 (`AISC_DCE`) |
| KV below 8 bits (KVQuant, TurboQuant study) | 4-bit: 1.7 x capacity, retrieval AUC 43.1 -> 42.3; FP8 itself 45.8 -> 43.1 vs BF16 | approximate | not used |
| KV eviction (SnapKV, PyramidKV, KVzip, SCBench) | degrade when one context serves several queries | approximate | not used |

Decision metric for the candidates stays the calibrated emulation: v0.13.0's 54 % SLO share corresponds to
"TTFT <= 26.9 x local solo estimate" in `c37_h2_rate_k5.25`; a candidate whose worst TTFT/est at k = 5.25 stays well
below that (with complete prompts for the questions) is predicted to pass the SLO under the emulated workload.

## 2026-12-18 02:25: literature survey 3 (measured accuracy of training-free prompt reduction) — report of a research agent, numbers read from arXiv HTML, not re-checked by me

- No paper measures lexical selection at 33 - 66 % kept on 100k+ inputs; published points are at 3 - 100 x reduction.
  BM25 at 1/3 on LongBench: average 44.0 -> 40.6, single-document QA 39.7 -> 32.3 (LongLLMLingua 2310.06839); 17 % of a
  novel: 55.8 -> 49.7 (NoCha 2406.16264). Self-Route (2407.16833): only 63 % identical predictions between retrieval
  and full context -> "same accuracy on average" is not "same answer per request".
- Target-model attention selection (GemFilter, EHPC, ILRe 2508.17892): average within 1 - 2 points at 5 - 10 x, losses on
  narrative QA (-6 to -11), summarisation (-1.5 to -8), counting.
- **Summarisation ROUGE barely tracks coverage**: head truncation costs 0 - 3 ROUGE points even at extreme cuts
  (InfLLM 2402.04617: En.Sum 24.7 with an 8k window vs 24.3 reading the whole book; Unlimiformer 2305.01625 on
  BookSum; HELMET 2410.02694). Nothing measured for a first third / half specifically.
- Unsafe under any selection: key-value / passkey / number retrieval, counting, ordering, multi-hop, comparison.

Consequences: (1) questions stay exact (complete prompt) - confirmed from three sides now; (2) the summary on a
prefix of the book (cand50 / cand51) is the variant the literature supports, and it shares its prefill with the
complete-prompt requests; a smaller prefix than a third is plausible for the score but each summary must still stay
above 0.6 x of its own baseline, so it is decided by the local measurement, not by the papers.
Queue reordered (`scratchpad/chain_1218.sh`): `c50_def_pub_k1`, `c50_h2_k5.25` (`val_c50.log`) -> `iblab`
(`full_a`, `full_b`, `v14`) -> `c51s_k2.9`, `c49_h2_k5.25` (`val_c49.log`).

### 02:20 check: `c45m_h2_k5.25` done (cand45 = v0.14.0, evaluation load, MTP on)

172 / 172, 0 errors, 7385 s; summaries 0.3543 (ref 0.3490), next 0.9572 (ref 0.9396), 0 below the floor against
the lowest reference; TTFT/est max 2.54, TPOT max 498 ms (p50 32). Same picture as the run without MTP: the
selection path has a large latency margin on the sample tasks - which the evaluation confirmed for latency and
refuted for accuracy. Kept only as the latency reference for the summary-only candidates.
Leaderboard file regenerated 12-18 00:54 KST, 11 rows shown (top 10 + one), ours not among them. Q&A: 43 comments,
nothing new. `c50_def_pub_k1` started 02:19.

### 03:20 check: `c50_def_pub_k1` (cand50: summary on the first 33 % of the book, questions complete; public client, real rate, default path)

60 / 60, 0 errors, 1202 s. Server log: selection "applied to plain summary tasks only", mode pre. Ten summaries:
mean 0.3870 against 0.3913 of the complete-prompt references (98.9 %), none below 0.6 x (lowest ratio 0.80,
book 114: 0.332 vs 0.412 - 0.421). TTFT/est max 5.60 (questions 5.55 - 5.60, summaries 2.65) at 3.5 x the evaluated
load on this card; TPOT max 246 ms. `c50_h2_k5.25` running since 02:47.
cand52 (sha256 in `docker images`) = same with ratio 0.2 (budget max(20 % of the body, 100k characters)); queued
last as `c52s_k2.9` (86 summaries only, `val_c52.log`).

## 2026-12-18 06:20 - 06:40: `c50_h2_k5.25` (prefix summaries: one below the floor, latency not better locally); **engine death in `iblab`**

### `c50_h2_k5.25` (cand50, 86 books x [summary on the first 33 % + complete-prompt next question], forced MTP, 02:47 - 05:33)

172 / 172, 0 errors, 9854 s. TTFT/est p50 7.68, p90 23.8, **max 40.0** (summaries p50 2.62 / max 30.9, questions
p50 12.5 / max 40.0); share within 6 / 8 / 10 / 15 x est: 47 / 53 / 60 / 74 %. TPOT max 238 ms. Next answers: 86 / 86
identical to the references (complete prompts -> exact). Summaries: mean 0.3460 vs 0.3490 (99.1 %), **1 below the
floor**: `en_sum/29/0` 0.143 vs 0.33 - 0.36 (0.42 x) - a title-guessing spiral ("This text is **"The Ash-Tree"**? No.
..."), 1196 tokens; next lowest 0.72 - 0.73 (books 57, 3). The salience skeleton of the same share had none below
0.76 in `c45m_h2_k5.25` and 0 below the floor in every run so far.

Reading:
- **No completed v0.13.0-equivalent run exists at k = 5.25** (`c37_h2_rate_k5.25` was stopped after 20 min on 12-16; the
  "54 % at 26.9 x" figure belongs to `c37_h2_emul_k2.9`). My 02:25 decision rule compared against a run that does not
  exist - corrected here. And the v0.14.0 mail (0.058 req/s with everything on time) puts the evaluated load factor
  of the complete-prompt server at 0.058 / 0.0415 ≈ 1.4, i.e. k ≈ 4.1 locally, between the two emulations.
- This card cannot show the gain of the summary-only candidates: the solo prefill estimates of the 86 books sum to
  ~9430 s of the ~9800 s of local work, so decode-only time is ~4 % here against ~29 % on the evaluation card
  (1350 of 4580 s). Locally cand50 is still overloaded at k = 5.25; on the evaluation card my projection stays
  ~3600 s of work for ~3300 s of arrivals (load factor ~1.1): better than v0.13.0, not a predicted pass.
- Prefix summaries are less safe than skeleton summaries (1 of 86 below the floor, wider spread).

### `iblab` (cand50 with AISC_PRUNE=0, InfiniteBench book QA / multiple choice, 3 requests at a time, book by book)

`full_a` (05:37 - 06:10): 123 / 123, mc mean 0.801, qa mean 0.075. `full_b` (the same 123 prompts again): 10 answers
(b00, b01, b02-mc: 9 of 10 outputs identical to `full_a`, none below 0.6 x), then **the engine died** at 06:10:19:
`ScatterGatherKernel.cu:203 ... index out of bounds` (device-side assert) -> EngineDeadError, HTTP 500 for every
later request. State at the step: three requests on book b02 decoding together (prompt 134656 / 134656 / 134657
tokens, all served from the cache: identical prompts of `full_a`, the book fetched from the host store), the third
one added in that step with 3 copy-on-write block copies (`cow: call #156`), another one 7 tokens into its answer
(first step in which the repetition guard looks at this batch). Saved: `results/iblab_server/server_crash.log`.
Suspects: (1) `loopguard.py` `logits.scatter_add_(1, H[:, n-1:], ...)` uses token ids read from
`all_token_ids` as scatter indices without a range check (the mask only zeroes the values); (2) MTP sampling;
(3) vLLM's own sampler. One such crash in an evaluation = errors for all later requests.
Reproduction with `CUDA_LAUNCH_BLOCKING=1` on 6 books started 06:33 (`results/repro1.log`). The queued chain
(`c51s`, `c49_h2`, `c52s`) was stopped for it.

## 2026-12-18 06:23 - 06:50: the engine death is the repetition guard reading a placeholder draft token; fixed (cand53)

- `repro1` (cand50, AISC_PRUNE=0, `CUDA_LAUNCH_BLOCKING=1`, 6 books, the 29 prompts three times): first pass fine,
  second pass dies at the same place as `iblab` `full_b` (after 10 answers, the questions of book b02). With blocking
  launches the error surfaces inside the guard: "loopguard: disabled after error AcceleratorError(device-side
  assert)" - the try/except catches it, but the CUDA context is already dead.
- `repro2` (3 books, the guard with a range check and `AISC_LOOPGUARD_DIAG=1` mounted): no death in three passes
  (14 / 14 each), four diagnostic lines, all the same case: `rows [5] of 6 ... slot=[13, 13, 0, 0, 15, 15]
  lp=[0, 1, 0, 1, 0, 1] ... first bad (row, position, id, is draft, count): [(5, 134657, -1, True, 1)]`.
  A request whose whole prompt is in the cache (the identical prompt sent before) enters decoding without a
  prefill step, so its draft row carries the placeholder id -1; if another request of the batch already has >= 5
  generated tokens the guard is active and `logits.scatter_add_(1, H[:, n-1:], ...)` gets -1 as an index.
- In v0.14.0 too (same file). It needs a repeated identical prompt while its KV is still cached plus a second
  request decoding in the same step; none of my earlier workloads repeats a prompt. No error in the v0.14.0
  evaluation, so the evaluation did not hit it - but one hit would have turned every later request into HTTP 500.
- Fix: `H = H.clamp(0, V - 1)` before the scatter (the mask already keeps such rows from changing a logit; the
  placeholder row's logits are discarded by vLLM anyway). Outputs of the passes after the fix: mc 6 / 6 identical,
  qa 6 - 8 of 8 identical to the first pass, none below 0.6 x.
- **cand53** (sha256:dfc5cb2e…) = cand49 (salience skeleton 33 % for plain summary tasks only, everything else
  complete, no second look) + this fix. Chosen over the prefix variant because the skeleton has had no summary
  below 0.76 x in four runs and the prefix variant lost one of 86.
- Running (`scratchpad/chain_1218c.sh`, started 06:50): `iblab2` on cand53 with AISC_PRUNE=0 - `full_c` (an
  independent complete-prompt run, compared with `full_a`), `full_d` (the repeat that killed cand50), `v14` (v0.14.0
  selection settings); then as shipped `c53_def_pub_k1` and `c53_h2_k4.1` (`results/val_c53.log`; k = 4.1 is the
  load factor ~1.4 that the two mails imply for the complete-prompt server).

### 12-18 08:30 - `iblab2` on cand53: exact runs are stable; a second robustness problem (server stall)

- `full_c` (cand53, AISC_PRUNE=0, complete prompts, wider set of 123 requests / 24 novels, 3 requests in flight):
  n=123, 0 errors, 1907 s, mc mean 0.801, qa mean 0.077. Against the independent run `full_a`: 0 of 123 below
  0.6 x, multiple choice 47/47 identical, QA 70/76 identical. Two complete-prompt runs agree on this kind of
  question, so the per-request floor is not at risk from run-to-run noise when nothing is removed.
- `full_d` (the same requests again, every book now loaded from the host store): 43 answers, 0 engine deaths (the
  loopguard range check holds), then **the server stalled**: `Running: 0 reqs, Waiting: 3 reqs, Deferred: 3 reqs,
  KV fetch: 0 waiting to start, 0 in progress, 2 completed waiting, GPU KV cache usage: 99.6%`, GPU 0 %, for 53+
  minutes until I stopped it. No exception in the log (`results/iblab2_server/server_hang.log`). The stall began
  right after a 185k-token book finished and 73.7k-token requests were admitted. `v14` on the wider set was not run.
- Reading of vLLM 0.34 `scheduler.py` (copy in `scratchpad/vsrc/`): host-store loads are asynchronous; a request
  whose load has finished is promoted in `_handle_blocked_waiting_request`; `--max-num-inflight-kv-loads` is unset
  in our start line (= no limit on loads that hold blocks at the same time). Hypothesis, not verified: several
  loads of the same prompt each take their own blocks, the pool fills, and none of the three can get the blocks it
  still needs.
- The validation of cand53 as shipped (`chain_1218c.sh`, `c53_def_pub_k1` just started) was stopped by PID to
  reproduce this first.
- Running (`scratchpad/repro3.sh`, 08:22): cand53, AISC_PRUNE=0, 9 books x 3 passes, (a) as is and (b) with
  `VLLM_EXTRA_ARGS=--max-num-inflight-kv-loads=1`; `scratchpad/watch_hang.sh` stops the client after 2 minutes
  without progress and saves `results/hang_<n>.log`.
- Both robustness problems (engine death, stall) need the same arrival pattern: an identical prompt sent again
  while its KV is only in the host store, several requests in flight. The two evaluations so far reported 0
  errors, so the evaluation has not produced it yet; that is no proof it cannot.

### 12-18 09:15 - `repro3`: the stall is reproducible; a limit of one in-flight host-store load removes it

cand53, AISC_PRUNE=0, 9 books (50 requests), 3 passes, 3 requests in flight, client timeout 420 s, 1 attempt.

| variant | pass 1 (books computed) | pass 2 (books from the host store) | pass 3 |
|---|---|---|---|
| a: as is | 50 answers, 711 s | 49 answers + 1 timeout, 479 s | 49 + 1 timeout, 463 s |
| b: `--max-num-inflight-kv-loads=1` | 50 answers, 717 s | 50 answers, 72 s | 50 answers, 76 s |

- In (a) both repeat passes stalled at the same place (`Running: 0, Waiting: 3, Deferred: 3, 2 completed waiting,
  pool 99.6 %`) and went on only because the client gave up one request after 420 s (its blocks were freed). With the
  4-hour client timeout of `iblab2` this was the endless stall. 0 engine deaths in both variants.
- In (b) no stall. Scores equal in all passes (mc 0.746, qa 0.089 - 0.091; 0 requests below 0.6 x of `full_a`).
  Answers from loaded KV differ in wording from freshly computed ones in ~10 of 32 QA requests (same score level),
  multiple choice 18/18 identical.
- `scratchpad/watch_hang.sh` did not fire: the stats line is printed only when something changes, so there are not
  12 lines in 135 s during a stall. Not needed after the client timeout was shortened.
- Side effect of the flag to weigh: with a limit set, vLLM puts requests whose KV can be loaded into a separate
  queue (`async_kv_waiting`), outside the queue that `edf.py` orders. That changes the admission order under load,
  which only a full load run can judge. Before choosing, the cause is measured: `repro4` (same run, block
  accounting logged at every load admission and every refused allocation of a block-holding request,
  `scratchpad/dev8/edf.py` mounted over the image's file).

### 12-18 09:35 - 10:00 - cause of the stall measured (`repro4`), fix `AISC_LOAD_ROOM` (`repro5`), cand54

- `repro4` (cand53 + block accounting log): a host-store load takes (prompt blocks + 6) blocks at admission
  (89472 tokens: free 252 -> 163; 148672: 252 -> 109). Upstream admits a load if it fits into
  free - (reservation of the other in-flight requests) - 1; a parked load's reservation is 0 at that time. At the
  stall: load of `b07/3` (185024 tokens, 177 blocks) parked, 75 free; load of `b08/0` (73728 tokens, 74 blocks)
  admitted next to it -> 1 free. After its KV arrived `b07/3` needs 3 more blocks for its last 13 tokens
  (`alloc FAIL st=WAITING nct=185024 ntok=185037 free 1->1 remaining=3 parked={'b09119aa': 3, '9a20d14b': 0}`,
  108000+ refused attempts), `b08/0` waits for its turn behind it, nothing is running, so nothing is ever freed.
  An exact-fit coincidence (the second load must leave fewer than 3 blocks while nothing else runs), hence rare, but
  final when it happens. The evaluation card's pool is smaller (224 blocks), the rule is the same.
- Fix (`aisc_patches/loadroom.py`, `AISC_LOAD_ROOM`, default 8 blocks, on by default, 0 = off): while at least one
  load is parked, `_inflight_prefill_reserved_blocks()` returns upstream's value + 8 x (parked loads + 1). Nothing
  changes while no load is parked, and the queues are untouched, so the admission order validated so far stays.
  Chosen over `--max-num-inflight-kv-loads=1`, which moves loadable requests to a queue that `edf.py` does not order.
- `repro5` (cand53 with the new files mounted, 9 books x 3 passes, client timeout 150 s): 50 / 50 / 50 answers,
  0 errors, repeat passes 68 s and 72 s (72 / 76 s with the flag, 479 / 463 s with the stall), 0 refused
  allocations of block-holding requests, 0 engine deaths, scores as before (mc 0.746, qa 0.089 - 0.091).
- **cand54** (sha256:894d33c7…) = cand53 + `loadroom.py` + its registration in `__init__.py`. Verified in the
  images: every other patch file, the entrypoint and all AISC_ defaults are identical to cand53.
- Validation as shipped started 09:56 (`scratchpad/chain_1218d.sh`): `c54_def_pub_k1` -> wider set fresh + 2
  repeats (3 in flight) + 1 repeat with 6 in flight, then 27 requests of the other InfiniteBench tasks (kv / passkey
  / number retrieval, code debug / run, math find / calc, dialogue, Chinese QA; `scratchpad/reqs_ib_misc.pkl`)
  fresh + repeat (`results/iblab3.log`) -> `c54_h2_k4.1` (`results/val_c54.log`).
  Pass criteria: 0 errors, 0 engine deaths, no stall, selection applied to summaries only, 0 summaries below the
  floor, question answers at the level of the references.

### 12-18 10:18 - 11:20 - cand54 as shipped: public sample and wider set

- `c54_def_pub_k1` (60 requests, the image's own path on this card): 0 errors, accuracy 0.8491, 0 engine deaths,
  selection applied 10 times = the 10 summaries (the 50 next / blank requests got the complete prompt), summaries
  1.010 x of the references with 0 below 0.6 x, TTFT/est max 5.30, TPOT max 212 ms, `AISC_LOAD_ROOM=8` enabled.
- `iblab3` (forced MTP path, wider set of 123 requests / 24 novels, client timeout 1500 s, 1 attempt):

| pass | in flight | answers / errors | time | mc mean | qa mean | below 0.6 x of `full_a` |
|---|---|---|---|---|---|---|
| `full_e1` (books computed) | 3 | 123 / 0 | 1852 s | 0.801 | 0.075 | 0 |
| `full_e2` (from the host store) | 3 | 123 / 0 | 165 s | 0.801 | 0.076 | 1 (`ib_qa/b23/1`) |
| `full_e3` | 3 | 123 / 0 | 178 s | 0.801 | 0.076 | 1 (same) |
| `full_e4` | 6 | 123 / 0 | 170 s | 0.801 | 0.077 | 1 (same) |

  No stall, no engine death in 492 requests (369 of them repeats, the pattern that produced both bugs).
  Multiple choice: 46 - 47 of 47 answers identical to the references.
  The flagged request is a wrong answer in every run, the references included: the first 110 characters are
  the same text, the reference scores 0.033 (one common word with the gold answer "Kristi Finn"), the repeat
  passes 0.0. Against `full_c` the fresh pass flags another one (`ib_qa/b12/3`, 0.048 vs 0.080, also wrong in
  all runs; `full_c` vs `full_a` differ there too). So this is wording noise on answers that score about 0,
  between two exact runs as well; it is not caused by cand54. It does show that a per-request floor relative to a
  near-zero baseline score can flag any server; v0.13.0 (the same numerical path) passed accuracy in the evaluation.
- Running: 27 requests of the other InfiniteBench tasks, then `c54_h2_k4.1`.

### 12-18 11:30 - cand54 as shipped: other InfiniteBench tasks (27 requests)

3 rows each of kv retrieval, passkey, number string, code debug, code run, math find, math calc, dialogue, Chinese
book QA (21k - 217k tokens, sample prompt layout, same server as the wider set):
- `full_m1` (computed): 27 answers, 0 errors, 1628 s. `full_m2` (from the host store): 27 answers, 0 errors, 28 s.
- 0 selections applied (none of these is a plain summary task), 0 engine deaths, no stall;
  `load_room: active (call #1000, 1 parked, ...)` shows the new rule was exercised.
- Answers are sensible for the retrieval tasks (passkey 3/3 and number string 3/3 contain the right digits, kv 2/3
  exact and the third names the right pair); repeat outputs identical in 21 of 27, scores equal per task except one
  dialogue request (0.04 -> 0.02, wrong in both runs - the same near-zero noise as above).
- Server-wide (wider set + other tasks, 546 requests): `iblab3 done; deaths: 0; selections applied: 0`.

### 12-18 11:31 - 14:20 - cand54 as shipped at the evaluated load (`c54_h2_k4.1`) and decision

86 books x (summary + next), forced MTP path, time scale 4.1 (= load factor ~1.4 the two mails imply).
- 172 / 172 answered, **0 errors**, 0 non-200, 0 engine deaths / tracebacks, no stall, `load_room` active.
- Selection: 86 `prune:` lines, none of them "task points at", in a run with 86 summaries; with the same
  `prune.py` (b75e77c7) the text check of 12-18 selected 86 / 86 summaries and 0 of 258 next / 172 blank. The
  client's `input_tokens` come from the workload file and cannot show it.
- Summaries: mean 0.3508 vs 0.3490 (1.005 x), **0 below 0.6 x**, lowest 0.73 x (`en_sum/86/0`).
- Next: 85 / 86 identical to `c37_h2_emul_k2.9`, mean 0.929 vs 0.940, 1 below 0.6 x: `en_sum_next/48/0` (complete
  prompt, "D." instead of "A.", 0.09). This is the known near-tie question: it flipped with a complete prompt on
  12-17 as well (`c42` run, 2 of 52 full-prompt answers differed from cand37). Every exact server that is not
  bit-identical to the baseline carries ~1 % per-question risk of this kind (12-08 soak: 4 of 430); v0.13.0 had
  the same path and passed per-request accuracy in the evaluation. Not caused by cand54's changes (scheduling
  only, the selection does not touch questions).
- Latency on this card (prefill-bound, not predictive): TTFT/est p50 8.67, max 66.4; TPOT max 208 ms.
- Repetition guard: 19 guarded rows in 22000 steps.

Decision under the user's approval of 12-18 ("ㅇㅇ 통과하면 제출해"; criteria stated to the user: 0 errors, 0
engine deaths, no stall, selection on summaries only, 0 summaries below the floor): all met -> push cand54 as v0.15.0.

**v0.15.0 pushed 2026-12-18 14:23 KST**: image sha256:894d33c76914... (cand54), manifest digest
sha256:3742c6cfc0852e78e030fa7091cc856c4355e883437403905af60033c82dbc05 (single platform, docker v2, 45 layers),
release v0.15.0 created by the workflow at 14:23:44 KST, repository commit 61a6607.

### 12-18 14:25 - local A/B at the same load: v0.13.0 image (cand37) at k = 4.1

`c37_h2_k4.1` (`results/val_c37k41.log`, ~2.7 h): the same 86-book scenario and time scale as `c54_h2_k4.1`, on the
image that the evaluation measured at 54 % SLO. The difference between the two runs is what cand54's summary-only
selection saves on this card; together with the v0.15.0 mail it gives one more point of the local-to-A100 relation.

### 12-18 17:29 - `c37_h2_k4.1` (v0.13.0 image) vs `c54_h2_k4.1` (v0.15.0) at the same load; cand55

| run | duration | errors | share TTFT <= 26.9 x est (all / next / summary) | <= 20 x | summaries vs ref | next below 0.6 x |
|---|---|---|---|---|---|---|
| `c37_h2_k4.1` (v0.13.0, eval: 54 % SLO) | 10656 s | 0 | 65 % / 72 % / 57 % | 42 % | 0.997, 0 below | 1 (`48/0`) |
| `c54_h2_k4.1` (v0.15.0) | 9918 s | 0 | **85 % / 79 % / 91 %** | 74 % | 1.005, 0 below | 1 (`48/0`) |

(est = the local solo estimate of the complete prompt; 26.9 x = the slack at which the local emulation matched the
evaluated 54 %. Comparison at the same k only; the evaluation's own share is not predicted.)
- **`en_sum_next/48/0` flips to "D." on the v0.13.0 image as well** (0.09 vs 1.0, same 47-token answer): the
  near-tie question is not a cand54 effect. Both images give it at this load.
- The selection saves 7 % of the run time here and moves the TTFT shares a lot - but mostly for the summaries
  (57 -> 91 %); the questions improve only 72 -> 79 % and are now the binding group.
- Reason found in `edf.py`: the deadline of a waiting request is arrival + S x scale x units(**prompt tokens as
  given to the engine**). For a selected summary that is a third of the book, so its deadline is far tighter than
  its real limit (10 x the baseline's solo run of the complete prompt) and it is admitted ahead of the questions
  that arrived with it.
- **cand55** (sha256:131b59f8…) = cand54 + full-size deadline: `prune.py` records the estimated complete size of a
  selected prompt (selected tokens x complete / kept characters) under a key of the selected token ids, and a
  wrapper of `AsyncLLM.generate` puts it into `sampling_params.extra_args["aisc_full_tokens"]`; `edf.py` uses
  units(max(prompt tokens, aisc_full_tokens)) for the deadline and keeps the actual size for the solo-time terms.
  Scheduling only (`AISC_PRUNE_FULL_DEADLINE=1` default, 0 = off). Running: `c55_def_pub_k1`, `c55_h2_k4.1`
  (`results/val_c55.log`, ~20:40).

**18:25 note - the GPU is shared with the desktop now.** Other processes (Xorg, a browser: 0.4 + 0.1 GiB) hold
845 MiB at `c55_def_pub_k1` and 1117 MiB at `c55_h2_k4.1`, against 574 MiB in all cand54 runs. KV pool:
`c54_def_pub_k1` 321,577 tokens, `c55_def_pub_k1` 304,596; `c54_h2_k4.1` 222,994, `c55_h2_k4.1` **203,405 (-9 %)**.
- `c55_def_pub_k1`: 0 errors, accuracy 0.8481, summaries 0.995 x / 0 below, `full-size deadline #1 (32177
  selected tokens, complete ~89326)` = the new path works; 1674 s vs 1141 s and TTFT/est max 7.61 vs 5.30 - not
  comparable (smaller pool, MTP off in both by the image's own choice).
- `c55_h2_k4.1` runs with a 9 % smaller pool than `c54_h2_k4.1`: a better result would count, a worse one is
  inconclusive and needs both images at the same fixed pool.

## 2026-12-18 15:48 - v0.15.0 result mail (read 20:50): FAILED on per-request accuracy, 0.0404 req/s

Mail (organizers, verbatim summary): all requests completed without error; only **~35 %** of the requests met the
per-request accuracy floor; the pass rate was relatively high in the low-load stages, accuracy fell sharply in the
higher-load stages together with very large latency, "so the main cause is processing delay at high load rather
than the model's accuracy itself".

| version | what | req/s | errors | accuracy (per request) | latency |
|---|---|---|---|---|---|
| v0.13.0 (cand37) | complete prompts | 0.0415 | 0 | passed | ~54 % SLO |
| v0.14.0 (cand45) | selection on questions too | **0.058** | 0 | ~30 %, "worst in high-load stages" | "no latency problem" |
| v0.15.0 (cand54) | selection on plain summaries only | **0.0404** | 0 | ~35 %, "worst in high-load stages" | "very large at high load" |

Readings:
- **v0.15.0 was slower than v0.13.0 in the evaluation** (0.0404 vs 0.0415), although it was 7 % faster locally and
  moved the local TTFT share from 65 % to 85 %. The local 86-book scenario (one summary + one question per book) does
  not represent the evaluation. Likely reason: in the evaluation a book carries several requests; a selected
  summary no longer shares the book's KV with the book's questions, so it adds a third of a book of prefill instead
  of saving decode room. The summary selection does not pay there.
- The organizers attribute the accuracy failures to latency at high load. With v0.13.0 the same delay was reported
  as an SLO failure; now late requests apparently fail the accuracy check (e.g. a client-side time limit that keeps
  what was streamed so far - my guess, not stated). Either way accuracy and latency are now the same problem:
  **capacity at the high-load stages**. v0.14.0's 0.058 req/s ("no latency problem") says the arrival rate is at
  most ~0.058 req/s; the complete-prompt servers do 0.040 - 0.042: ~1.4 x short, as estimated on 12-16.
- I had read v0.14.0's failure as an effect of the selection on questions only; the same "high-load stage" pattern
  in v0.15.0 (questions exact) shows that part of it was load as well.

Consequences:
- cand55 (= cand54 + full-size deadline) is not a submission candidate: it keeps the summary selection, and the
  local scenario that would judge it has just been shown not to predict the evaluation.
- New local benchmark needed before any further submission: books with several questions each (InfiniteBench
  book QA / MC + a summary per book, `reqs_ib_qamc.pkl` books), staged arrival rates rising to overload, scored
  like the evaluation (answers late past a limit count as failures). First check that it reproduces the ordering
  of the mails (v0.14.0 fastest, v0.13.0 slightly ahead of v0.15.0), then measure a plain vLLM baseline on it.

`c55_h2_k4.1` (finished 20:50, pool 203k tokens vs 223k for cand54): 0 errors, same answers as cand54 (summaries
1.005 x, next 85 / 86 identical, the same `48/0`), 10903 s vs 9918 s, TTFT share <= 26.9 x est 71 % (next 72 %,
summaries 70 %) vs 85 % (79 / 91 %). Worse, with a 9 % smaller pool - not conclusive, and moot after the mail.

### 12-18 21:00 - eval-shaped local benchmark (`scratchpad/val_book.sh`), first check: does it reproduce the mails?

The organizers' client (`2627/client/bench.py`) sends a stage's requests **book after book** (summary, then that
book's questions), Poisson arrivals. My load runs since 12-14 used `ORDER=shuffle` with one question per book: no
locality between a summary and its questions, which is exactly where the summary selection costs (a selected
summary shares no KV with the questions that follow it). New benchmark: 29 books (every third of the 86), summary +
3 next + 2 blank per book (174 requests), `ORDER=book`, RATE 0.1 / 2.9, forced MTP. Runs: `bk_c37_k2.9`
(v0.13.0), `bk_c54_k2.9` (v0.15.0), `bk_c45_k2.9` (v0.14.0), `results/val_book.log`. Valid only if the ordering
of the mails comes out: v0.14.0 fastest (0.058), v0.13.0 slightly ahead of v0.15.0 (0.0415 vs 0.0404).

`bk_c37_k2.9` (v0.13.0, book order, 174 requests, RATE 0.1 / 2.9): 0 errors, 4262 s, req/s 0.0408 = the arrival
rate, TTFT/est max 4.4 (p50 0.40), prefix hit rate ~80 %: **not overloaded at all** - at this rate the server keeps up
easily, so the run cannot separate the images. The evaluation's failures sit in its high-load stages, whose rate is
higher. Stopped the chain (`bk_c54_k2.9` had just started), restarted at RATE 0.1 / 1 (`bk_*_k1`, arrivals
over ~1740 s) to measure each image's sustained capacity on this shape: cand37, cand54, cand45.

### 12-19 00:50 - capacity on the book-ordered shape (RATE 0.1, k = 1): v0.13.0 vs v0.15.0

| run | duration | req/s | TTFT/est p50 / max | > 10 x est | mean TTFT sum / next / blank | prefix hit (ext.) | pool |
|---|---|---|---|---|---|---|---|
| `bk_c37_k1` (v0.13.0) | 3569 s | **0.0488** | 6.44 / 11.3 | 14 of 174 | 736 / 737 / 717 s | 79.1 % (10.4 %) | 216k |
| `bk_c54_k1` (v0.15.0) | 3608 s | **0.0482** | 9.27 / 13.6 | 64 of 174 | 95 / 970 / 991 s | 67.7 % (6.8 %) | 213k |

- 0 errors, 0 engine deaths in both; accuracy 0.8615 / 0.8654 (scores at the level of each other).
- **Same direction as the mails**: v0.15.0 slightly below v0.13.0 (-1.2 % here, -2.7 % in the evaluation) although
  it prefills far fewer summary tokens; the prefix hit rate drops 79 -> 68 %: the selected summary no longer warms
  the book for its questions, which then pay the full book themselves. Summaries become fast (95 s), questions
  slow (970 s): 64 requests above 10 x instead of 14.
- `bk_c45_k1` (v0.14.0, expected clearly fastest) running. If it comes out on top, the benchmark reproduces the
  ordering of all three mails and is the yardstick from here on.

### 12-19 01:40 - `bk_c45_k1` (v0.14.0): the book-ordered benchmark reproduces all three mails

| run | req/s (RATE 0.1 offered) | duration | > 10 x est | mails |
|---|---|---|---|---|
| `bk_c45_k1` v0.14.0 | **0.0994** (keeps up) | 1750 s | 0 | 0.058, "no latency problem" |
| `bk_c37_k1` v0.13.0 | 0.0488 | 3569 s | 14 | 0.0415, SLO ~54 % |
| `bk_c54_k1` v0.15.0 | 0.0482 | 3608 s | 64 | 0.0404, high-load collapse |

- Ordering and character match the mails: the selection on every request (v0.14.0) keeps up; the two servers that
  read whole books are capacity-bound, v0.15.0 a little worse. **This is the yardstick from now on.**
- Against `bk_c37_k1`, v0.14.0 has 0 requests below 0.6 x on these sample-style tasks (139 / 145 questions
  identical) while the evaluation failed ~70 %: the hidden tasks are not the sample's (as concluded on 12-18).
- Calibration: v0.13.0 needs 0.0994 / 0.0488 = 2.0 x here but 0.058 / 0.0415 = 1.4 x in the evaluation, so the
  evaluation's high load corresponds to RATE 0.1 / ~1.47 on this card. Running `bk_c37_k1.47` to check that
  v0.13.0 there shows the evaluation's picture (overloaded, roughly half of the requests late).
- Where v0.13.0's time goes on this shape: one cold prefill per book (prefix hit 79 % = the other five requests
  reuse it); the solo-prefill estimates of the 29 books sum to ~3030 s of the 3569 s run. So it is prefill-bound,
  and the quadratic (attention) part of the estimate is ~60 % of a 130k-token prefill on this card. A pass needs
  ~1.4 x cheaper book prefill, or an approximation that every request of a book shares and that keeps the
  per-request floor on the hidden tasks.

`bk_c37_k1.47` (calibration, RATE 0.068): 0 errors, 3096 s for arrivals over ~2560 s, req/s 0.0562 of 0.068
offered, TTFT/est max 7.2 (p50 2.0). Mildly overloaded; the evaluation's ratio (v0.14.0 / v0.13.0 duration 1.4)
lies between k = 1 (2.0) and k = 1.47 (1.12), i.e. roughly k = 1.2. The evaluation is staged, so its high-load stage
is harsher than its average; k = 1 is the stress point to optimise against.

Next (02:38): `dg_c37_k1` = `bk_c37_k1` again with `scratchpad/sampler.py` recording every second the engine's
running / waiting counts, prompt and generation token counters and the GPU utilisation
(`results/samp_dg_c37_k1.jsonl`): how much of the overloaded time is prefill, decode-only with requests waiting,
or idle with requests waiting. Exact levers can only take the last two.

### 12-19 03:35 - `dg_c37_k1` (instrumented repeat of `bk_c37_k1`) and clock normalisation

- Same image and scenario as `bk_c37_k1`, but 3082 s instead of 3569 s (req/s 0.0565 vs 0.0488): the 3090's sustained
  SM clock differs between runs (hostmem samples: mean 1058 vs 1183 MHz). Duration x mean clock: 3.77 vs 3.65
  G-cycles (3 % apart). **Local A/B comparisons must be clock-normalised** (or interleaved); raw durations vary
  ~15 % with the card's temperature. Normalised: `bk_c54_k1` 4.34 G-cycles = **+17 % against v0.13.0**, which is
  the evaluation's direction; `bk_c45_k1` 2.12 (arrival-bound).
- All `bk_*` runs started **without MTP** ("MTP engine short ... a fixed pool may take 4.63 GiB, not enough"): the
  desktop holds ~760 MiB of the card. The evaluation runs with MTP. The shape is prefill-bound, so this mostly
  affects decode time, but it is a difference to keep in mind.
- Per-second samples (`results/samp_dg_c37_k1.jsonl`): requests were waiting in 2997 of 3131 s; in none of those
  seconds was the GPU below 30 % utilisation. Generation advanced in 1598 of the waiting seconds (26.5k of 28.4k
  tokens generated while others waited). Without MTP each generated token is a decode step for its row; at 1 - 3
  decoding rows and ~45 ms per step that is roughly 20 - 30 % of the GPU time, the rest is prefill.
- Consequence: there is no idle time to recover. Exact levers are limited to (a) cheaper decode steps (MTP on, as on
  the A100; decode rows riding in prefill steps), worth at most the ~20 - 30 % decode share, and (b) faster prefill
  kernels. The 1.4 x needed for the evaluation is at or beyond the sum of both.

### 12-19 03:36 - 04:30 - sparse prefill attention, accuracy test (`sp_lab.sh`)

- First attempt ran on cand37, which predates `AISC_ATTN_SP` (no "attn_sp ... ON" line): it was one more exact run
  of the wider set (kept as `full_x37`): 1781 s, mc 47 / 47 at 0.801 (46 identical), qa mean 0.076, **3 of 76 QA
  below 0.6 x of `full_a`** (`b12/3`, `b19/3`, `b23/1`, all wrong answers scoring ~0.03 - 0.08 in every run). So two
  exact servers already differ on ~4 % of these free-form QA requests under the per-request rule, purely through
  wording of wrong answers with near-zero scores. Any comparison on this set must count those as noise.
- Restarted 04:27 on cand54 with `AISC_PRUNE=0 AISC_ATTN_SP=4` (log: "sampled far-context prefill attention ON:
  every 4-th token (weighted) beyond the first 1024 and the last 4352 tokens; dense for the last 4096 prompt tokens
  and all decode steps"): wider set + other tasks, against `full_a` / `full_c` / `full_m1`.
- (Process note: an earlier kill used `pgrep -f` with a pattern that was also in the killing command's own line and
  ended that shell; the test was then stopped by explicit PIDs. Kill by PID only.)

### 12-19 05:15 - sparse prefill SP=4, accuracy result (`results/splab4.log`)

- cand54 + `AISC_PRUNE=0 AISC_ATTN_SP=4`, 0 errors, 0 engine deaths. Wider set 123 / 123 in 1427 s against 1781 -
  1907 s for exact runs (~1.25 - 1.3 x, not clock-normalised).
- MC: 0 of 47 below 0.6 x (46 identical answers). QA mean 0.076 (exact 0.075); below 0.6 x: 3 against `full_a`
  (`b03/0` 0.049 -> 0.026, `b04/2` 0.217 -> 0.109, `b23/1`), 4 against `full_c`. Exact-vs-exact noise is 3 / 76.
  The answers are the same content in other words (`b04/2` names the right book in both; the scorer penalises the
  longer phrasing). Exact runs show the same effect (`b19/3` full_x37 0.074 vs 0.211 for the same answer).
- Other tasks (27): 2 below against `full_m1` (dialogue `m23` 0.04 -> 0.026, math_calc `m19` 0.02 -> 0.0: near-zero
  wrong answers); code_debug `m11` 0 -> 0.086; retrieval (kv, passkey, number_string) identical.
- Verdict: accuracy within the exact-run noise on these sets. Speed on the book-ordered benchmark next
  (`sp4_c54_k1`, compare G-cycles with `bk_c37_k1` 3.77 / `dg_c37_k1` 3.65).

### 12-19 06:05 - `sp4_c54_k1`: sparse prefill SP=4 on the book-ordered benchmark

cand54 + `AISC_PRUNE=0 AISC_ATTN_SP=4`, k=1, same scenario as `bk_c37_k1` (MTP trial fell back to no-MTP in all
three runs, so they are comparable).

| run | dur | mean SM MHz | G-cycles | TTFT/est p50 / max | share <= 3x / 6x / 10x est | acc |
|---|---|---|---|---|---|---|
| `bk_c37_k1` v0.13.0 | 3569 s | 1071 | 3.82 | 6.44 / 11.3 | 32 / 49 / 92 % | 0.8615 |
| `dg_c37_k1` v0.13.0 | 3082 s | 1195 | 3.68 | 2.46 / 8.2 | 56 / 71 / 100 % | 0.8626 |
| `bk_c54_k1` v0.15.0 | 3608 s | 1211 | 4.37 | 9.27 / 13.6 | 37 / 41 / 63 % | 0.8654 |
| `bk_c45_k1` v0.14.0 | 1750 s | 1228 | 2.15 | 1.15 / 6.3 | 85 / 99 / 100 % | 0.8683 |
| **`sp4_c54_k1`** | 2531 s | 1181 | **2.99** | 2.23 / 6.8 | 61 / 92 / 100 % | 0.8525 |

- 0 errors, 0 engine deaths, req/s 0.0687 (v0.13.0 0.0488 / 0.0565). Clock-normalised **1.23 - 1.28 x** less work
  than v0.13.0; the ~1.4 x estimated for a full pass is not reached, but the TTFT tail is far better than either
  v0.13.0 run.
- Per-request accuracy against both exact runs: **1 of 174 below 0.6 x**: `en_sum_next/51/0` (192,894 tokens),
  multiple choice, exact runs (c37 x2, c54, c45) all answer B (correct, 1.0), sparse answers C (0.08). 139 / 174
  identical outputs (exact vs exact: 154 / 174, 0 below). So sparse attention does flip a long-context answer here.
- Image `aisc2627:cand56` built (sha256:47709cb3…): cand54 code (patch files identical), Dockerfile gains
  `AISC_ATTN_SP_DEFAULT` (set 4), `AISC_PRUNE_DEFAULT=0`. The unused cand55 prune/edf changes were reverted
  (diff kept in scratchpad `cand55_prune_edf.diff`).
- Next: first-token probabilities of the flipped request on cand56 and cand37 (`scratchpad/probe_mc.py`): a near tie
  in the exact model would make it the same class as the ~1 % run-to-run flips seen in the soaks of 12-08.
- Probe 07:56 (`results/probe_mc.log`, solo requests, temperature 0, top-5 first-token probabilities):
  `en_sum_next/51/0` cand56 (sparse) B 0.491 / C 0.382 / D 0.110, cand37 (exact) B 0.475 / C 0.370 / D 0.136.
  Both answer B solo; the sparse model's distribution is within ~0.02 of the exact one. The flip in `sp4_c54_k1`
  is a near tie (margin ~0.1) decided by the execution path under load (cached book prefix, chunking), the same
  class as the ~1 % run-to-run flips of the 12-08 soaks. `/51/1` (A 0.60 vs 0.66) and `/51/2` (B 0.87 vs 0.90)
  also match.
- Gap found: no sparse run so far had MTP active (the local card always falls back; the eval card runs MTP).
  `val_book_mtp.sh` (scratchpad): books 29,51,43,92,33,146,89,4 (all < 200k tokens), k=1, `AISC_MIN_MODEL_LEN=200000`
  so MTP stays on locally: `mtp_c56_b8` (cand56) then `mtp_c37_b8` (cand37) for the per-request comparison.

### 12-19 08:32 - sparse with MTP on (`val_book_mtp.sh`, books 29,51,43,92,33,146,89,4, k=1, MIN_MODEL_LEN 200000)

| run | dur | req/s | TTFT/est max | share <= 3x | acc | MTP |
|---|---|---|---|---|---|---|
| `mtp_c37_b8` exact | 854 s | 0.0562 | 4.4 | 69 % | 0.8864 | on, mean acceptance 1.68 |
| `mtp_c56_b8` cand56 | 695 s | 0.0691 | 3.5 | 83 % | 0.8697 | on, mean acceptance 1.68 |

- Both 0 errors, one engine init each, no traceback: sparse + MTP runs cleanly. 1.23 x shorter (raw).
- Per request: 39 / 48 identical; summaries 0.318 -> 0.343 (better); blanks 1.0 / 1.0; **next 1.0 -> 0.958: again
  book 51** (`en_sum_next/51/0` of this scenario, exact B correct, sparse D, 0.0 -> below the floor). Two of two
  book-order scenarios flip one book-51 multiple-choice question; exact-vs-exact runs flip none of 174.
- Why solo and loaded runs differ: `attn_seg.py` picks the sampling phase as `st["uses"] % SP`, a global call
  counter, so which far tokens are sampled depends on the server's history. Outputs of the sparse server are
  therefore not reproducible across scenarios, and near-tie questions (book 51: B 0.47 / C 0.37 even exact) can go
  either way.
- Estimated rate: ~1 - 2 % of long-context multiple-choice answers flip (1 / 174, 1 / 48). Whether the evaluation
  tolerates that is unknown: v0.13.0 passed both accuracy criteria with exact serving (whose local run-to-run flip
  rate is ~0 - 1 %), v0.12.0 failed with ~8 % below the floor.
- Decision 08:40: not pushed automatically. The criterion given to the user was "no accuracy risk", and this is a
  measured, reproducible risk; asked the user whether to spend the 12-19 slot on cand56 as a measurement.

### 12-19 09:19 - `sp8_c56_k1`: SP=8 on the book-ordered benchmark

- 0 errors, 0 tracebacks, 2383 s at 1205 MHz = **2.87 G-cycles** (SP=4 2.99, v0.13.0 3.68 - 3.82): only 4 % more
  than SP=4. TTFT/est max 5.8, 100 % <= 6x. acc 0.8629.
- Per request: 142 / 174 identical to the exact runs; 1 below the floor, `en_sum_next/141/2` (1.0 -> 0.18), a
  different book than SP=4's flip (book 51 is correct here). Same rate, different question: consistent with
  history-dependent sampling deciding near ties.
- Conclusion: far-context attention is no longer the bottleneck after SP=4; the sparse lever saturates at
  ~1.3 x. The rest of a book's prefill (MLP, linear-attention layers, the dense recent window) dominates.

### 12-19 10:06 - `c56_k1`: the cand56 image itself (defaults only) on the book-ordered benchmark

- 0 errors, 0 tracebacks, peak 22,520 MiB server, 2444 s at 1224 MHz = **2.99 G-cycles** (same as `sp4_c54_k1`:
  the measurement repeats). TTFT/est max 6.0, 99 % <= 6x. acc 0.8570.
- 141 / 174 identical to the exact runs; 1 below the floor: `en_sum_next/141/2` again (as with SP=8), book 51 correct
  this time. Three sparse runs, three single flips, each on a near-tie question of a long book.
- Reference for the accuracy risk: between the exact images c7 and c8 (12-08 soaks) 6 of 430 next / blank answers
  flipped (1.4 %), and the exact v0.13.0 later passed both accuracy criteria in the evaluation. The sparse flip rate
  (0.6 - 2 %) is of the same order.

### 12-19 10:21 - solo prefill timing and the SLO calibration for cand56

- Solo cold TTFT (`results/ttft_solo.log`, same card, ~1200 MHz at start): book 29 summary (196,417 tokens) exact
  92.5 s -> sparse 64.9 s (1.43 x); book 4 (136,107) 60.7 -> 46.6 s (1.30 x). With sparse on, the cost is flat at
  ~0.33 ms / token: the remaining prefill is the per-token part (MLP, linear-attention layers), not attention. No
  more to gain from attention approximations (SP=8 confirmed: +4 %).
- Calibration of the local SLO threshold with the three mails at k=1: v0.14.0 "no latency problem" with local
  TTFT/est max 6.27 (99 % <= 6x); v0.13.0 46 % late with 49 - 71 % <= 6x (two runs). So the evaluated limit is
  roughly 5 - 6.3 x the local exact-solo estimate. cand56: max 6.0 (`c56_k1`) and 6.8 (`sp4_c54_k1`), 99 % / 92 %
  <= 6x: at the boundary, a pass of the latency criterion is plausible but not assured.
- The worst ratios are whole long books (40, 29, 43; all six requests ~5.9 - 6.8 x) that wait ~1,600 s behind other
  books: capacity, not ordering.
- Next: `c56_k0.9` (10 % more load) for the sensitivity of that margin.
- `c56_k0.9` (11:08, 10 % more load): 0 errors, 0 tracebacks, 2.99 G-cycles, TTFT/est max 6.7, 88 % <= 6x (k=1: 99 %),
  72 % <= 5x. The margin is thin: at the calibrated 5 - 6.3 x limit, 10 % more load than k=1 costs ~10 - 25 % of
  the requests.

### 12-19 12:03 - third v0.13.0 run (`c37_k1_r3`) and the threshold calibration again

- 0 errors, 2911 s at 1257 MHz = 3.66 G-cycles (the three cand37 runs: 3.82 / 3.68 / 3.66). TTFT/est max 7.6.

| run | <=4x | <=5x | <=5.5x | <=6x | <=6.3x | <=7x | max |
|---|---|---|---|---|---|---|---|
| `bk_c37_k1` | 39 % | 45 % | 48 % | 49 % | 49 % | 56 % | 11.32 |
| `dg_c37_k1` | 66 % | 69 % | 70 % | 71 % | 72 % | 79 % | 8.21 |
| `c37_k1_r3` | 67 % | 71 % | 72 % | 72 % | 79 % | 94 % | 7.60 |
| `bk_c45_k1` | 95 % | 98 % | 99 % | 99 % | 100 % | 100 % | 6.27 |
| `sp4_c54_k1` | 64 % | 84 % | 87 % | 92 % | 95 % | 100 % | 6.80 |
| `c56_k1` | 70 % | 88 % | 92 % | 99 % | 100 % | 100 % | 6.03 |
| `c56_k0.9` | 60 % | 72 % | 81 % | 88 % | 93 % | 100 % | 6.69 |
| `sp8_c56_k1` | 79 % | 93 % | 97 % | 100 % | 100 % | 100 % | 5.81 |

- The mails say v0.14.0 was entirely on time (needs a limit >= 6.3x if local k=1 = evaluation) and v0.13.0 was 54 %
  on time (local k=1 gives 49 - 79 % at 6 - 6.3x, mean ~66 %). The two do not fit one limit at k=1: for a
  capacity-bound server the evaluation is somewhat harsher than local k=1 (closer to k=0.9), while an arrival-bound
  one (v0.14.0) is on time in both. Under that reading cand56 lands near `c56_k0.9`: ~88 - 93 % on time, i.e. a
  full latency pass is possible but less likely than not. Estimated chance of passing both criteria: ~20 - 30 %.

### 12-19 13:30 - `sp8_c56_k0.9`: SP=8 at 10 % more load

- 0 errors, 0 tracebacks, 2.88 G-cycles. On time: <=5x 85 %, <=6x 97 %, <=6.3x 99 %, max 6.39 (SP=4 at k=0.9: 72 /
  88 / 93 %, max 6.69). The 4 % less work buys a visibly better tail at this load.
- Flips against the exact run: 2 of 174 (`en_sum_next/1/1` 1.0 -> 0.24, `en_sum_next/141/2`); SP=8 so far 1 + 2 of
  348, SP=4 1 + 1 + 1 of 522 (+ 1 / 48). Slightly more flips for a better latency margin.
- Next: `mtp_sp8_b8` (MTP on, 8 books) so that an SP=8 image could also be submitted.
- `mtp_sp8_b8` (13:47, SP=8, MTP on, 8 books): 0 errors, one engine init, speculative decoding on, no traceback,
  682 s (SP=4 695 s, exact 854 s). 39 / 48 identical to `mtp_c37_b8`; 1 below the floor, the same book-51
  question as SP=4. Image `aisc2627:cand57` = cand56 with `AISC_ATTN_SP_DEFAULT=8` (same code, only that default).

## 2026-12-19 16:01 KST: v0.16.0 = cand57 SUBMITTED (user approved: "ㅇㅇ SP=8로 제출")

- Image `aisc2627:cand57` (sha256:36e90edf…), manifest sha256:d39d146f…, single-platform docker v2 (linux/amd64).
- = v0.15.0 code (cand54) with build-arg defaults `AISC_PRUNE_DEFAULT=0` (no prompt selection: every request sees its
  complete prompt) and `AISC_ATTN_SP_DEFAULT=8` (sampled far-context prefill attention; prompts >= 32k tokens; first
  1024 / last 4352 tokens, last 4096 prompt rows and all decode steps dense). Other build args as cand54.
- Expected (local calibration): ~1.3 x v0.13.0's capacity; latency criterion at the boundary (99 % on time at 10 %
  more load than k=1), multiple-choice flips ~1 % (near ties). Estimated chance of passing both: ~20 - 30 %. The mail
  will tell (a) the share on time at ~1.3 x capacity, (b) whether ~1 % near-tie flips pass the per-request floor.

## 2026-12-19 ~17:40: v0.16.0 result mail — latency passed, per-request accuracy failed

Mail: status failed, 0.0482 req/s. "Only ~33 % of all requests passed the per-request accuracy floor; with no
errors, every request also passed the latency criterion, so it is not a load / resource problem. In the high-load
stages the mean accuracy fell to ~5 % of the reference" ("model accuracy itself").

- **Latency: first full pass** (sparse SP=8, complete prompts). ~1.3 x v0.13.0's capacity was enough.
- Accuracy: 5 % of the reference at high load is not near-tie flips (~1 % locally) - outputs are destroyed, and only
  under load. v0.14.0 ("worst in the high-load stages"), v0.15.0 (35 %, high load) and v0.16.0 (33 %, high load) all
  failed this way; v0.13.0 passed both accuracy criteria. Default-on features in all three failing images and absent
  from v0.13.0: **loopguard** (logits processor that follows MTP draft rows), loadroom (scheduling only), and edf /
  __init__ changes. Prime suspect: loopguard under MTP with many concurrent decoding requests - the local book-order
  runs had MTP off and few concurrent decoders, so they never exercised that path.
- Reproduction `val_conc.sh` (scratchpad): all 86 books truncated to 60k characters, summary + 3 next + 2 blank,
  516 requests at t=0, MTP forced on (`AISC_MIN_MODEL_LEN=200000`): `conc_c57` (v0.16.0), `conc_c37` (v0.13.0),
  `conc_c57_nolg` (v0.16.0 with `AISC_LOOPGUARD_ON=0`).

### 12-19 18:10 - ROOT CAUSE of the accuracy failures of v0.14.0 - v0.16.0: the repetition guard (loopguard)

- `val_conc.sh` (430 requests at once, MTP on, 7k-token prompts, summary + multiple choice): v0.16.0, v0.13.0 and
  v0.16.0 without loopguard all score the same (summary ~0.30, next ~0.97). Not a concurrency bug.
- `probe_struct.py` (8 prompts whose correct output repeats n-grams: code, table, numbered list, JSON, unrolled C,
  translations, SQL inserts, HTML), cand57 with / without `AISC_LOOPGUARD_ON`, MTP on, temperature 0: **7 of 8
  outputs change, several destroyed** - the JSON array is abandoned mid-way ("I cannot complete the JSON array as
  requested because the output was cut off"), the unrolled matrix code gets `A[0)[2]` / `A[0)(1)`, the SQL inserts
  become "-- Add 25 more rows following the same pattern", the list gives "1936 squared is 1", the HTML/CSS diverges.
  150 guarded rows in 2000 steps (vs 28 on the summaries).
- The 6:4 rule (a 6-gram at most four times) was tuned on summaries only; legitimate structured output repeats
  6-grams all the time. The hidden evaluation evidently contains such tasks: v0.14.0, v0.15.0 and v0.16.0 (three
  different approximations, all with loopguard) passed only 30 - 35 % per request; v0.13.0 (no loopguard) passed.
  The "high-load stage" wording of the mails was probably where those tasks sit, not a load effect.
- Fix: `AISC_LOOPGUARD_DEFAULT=0` -> image cand58 = cand57 (SP=8, complete prompts) without the guard. The guard is
  not to be used again in any form that acts on ordinary output.
- cand58 validation (18:23 - 19:11): structured outputs 8 / 8 identical to v0.13.0 (and to cand57 with the guard
  off). `c58_k0.9`: 0 errors, 0 tracebacks, peak 22,779 MiB, 2 flips vs `bk_c37_k1` (the same two as
  `sp8_c56_k0.9`), but 2534 s at 1278 MHz = 3.24 G-cycles against 2.88 for `sp8_c56_k0.9` (cand57 settings), on
  time <=6.3x 94 % vs 99 %. Output tokens +3 % (4 summaries reach the 1200 cap without the guard vs 2) - too
  little for 12 %. Repeat runs of one image differ by <= 4 %, so this needs an A/B: `c58_k0.9b` then `c57_k0.9b`
  (`results/val_book_ab58.log`).
- A/B result (19:15 - 20:44, same book order, k=0.9, back to back):

  | run | image | G-cycles | ≤6x | max ratio | flips vs bk_c37_k1 | acc ratio |
  |---|---|---|---|---|---|---|
  | c58_k0.9b | cand58 (no guard) | 2409 s x 1149 MHz = 2.77 | 90 % | 6.73 | 2 (next/141/2, next/1/1) | 0.992 |
  | c57_k0.9b | cand57 = v0.16.0 | 2452 s x 1300 MHz = 3.19 | 89 % | 7.03 | 4 (+ next/51/0, sum/146/0) | 0.980 |

  0 errors, 0 tracebacks in both. Without the guard the server is not slower; the 3.24 of `c58_k0.9` was run noise
  (one image varies 2.77 - 3.24 G-cycles at k=0.9). v0.16.0 passed the evaluation's latency criterion on every
  request, so cand58 should do the same. cand58's only accuracy loss against the exact v0.13.0 is the same two
  near-tie next-sentence flips in every sparse run (1.1 %); whether these stay above the per-request floor share
  is unknown. Candidate for the 12-20 slot: cand58 as v0.17.0.
- `c58_k1` (20:46 - 21:27): 0 errors, 0 tracebacks, peak 22,391 MiB, 2482 s x 1245 MHz = 3.09 G-cycles, <=6x 91 %,
  max 6.75 (`c56_k1` / `c37_k1_r3` for comparison: 7.6 for v0.13.0). Flips vs `bk_c37_k1`: 3 - the two near-tie
  next-sentence questions and **en_sum/14/0: 0.03 vs 0.44, a degenerate loop** ("...? No. This text is **Malorie
  Blackman's *Noughts & Crosses*? No. This text is ..." to the 1200 cap). A scan of the cand58 runs (40-char
  substring >= 5 times) finds a second loop: `c58_k0.9` en_sum/79/0 ("...? No, the text is **R. M. Ballantyne's**
  novel ...? No, ..."), reaching the cap but still 0.22 vs 0.31 (above the floor). No loop in any exact run
  (bk_c37_k1, c37_k1_r3, and dozens of older runs of en_sum/14/0, all "The Book of Dust") nor in the guarded sparse
  runs. Mechanism: the far-context sample makes the model unsure of the book's identity and it falls into a
  "? No, it is X" self-correction loop; the guard used to break these. cand58 loop rate: 2 / 522 requests, 1 below
  the floor. Repeat `c58_k1b` started 21:30 for more samples.
- Loops are not new with sparse: a scan of all 6952 unique past outputs (`scratchpad/scan_period.py`, a block of
  >= 24 chars repeated >= 3 times consecutively) finds 51, every one a loop, all in en_sum - including exact
  v0.13.0 runs (`conc_c37` en_sum/119/0, older exact images on books 12, 48, 54, 79) and struct probe 5 (the
  pangram translation loops in its thinking on v0.13.0 too). No loop-free output has even 3 consecutive copies.
  Sparse prefill moves which books loop (14 under `c58_k1`, never under exact runs of that book).
- An exact-period rule (ban the start of the 4th copy) would be safe for the outputs we have but, per the
  2026-12-16 lab, exact-repeat rules (32:1) leave 4 of 7 spirals looping; the spirals vary slightly. Not pursued
  for now. Option kept for later: the old 6:4,32:1 guard only on requests with prompts >= 32k tokens (the requests
  sparse touches), so short structured tasks are untouched - risky if the hidden long-prompt tasks include
  structured output, which we cannot see.
- `c58_k1b` (21:30 - 22:13): 0 errors, 0 tracebacks, peak 23,149 MiB (server), 2537 s x 1229 MHz = 3.12 G-cycles,
  <=6x 87 %, max 7.16. Flips vs `bk_c37_k1`: 3 - the same two next-sentence questions and **en_sum/14/0 again a
  loop** (0.11 vs 0.44). Book 14 loops in both k=1 runs of cand58 and in neither k=0.9 run; it is systematic for
  this book under sparse prefill, not a rare accident. cand58 below the floor: 1.7 % of requests at k=1 (3 / 174,
  both runs), 1.1 % at k=0.9.

## 2026-12-20 00:03: v0.17.0 = cand58 pushed

- Image `aisc2627:cand58` (sha256:54a5e9bf...) = v0.16.0 (cand57) with `AISC_LOOPGUARD_DEFAULT=0`; build args as
  v0.16.0 otherwise (SP=8, PRUNE=0, MTP auto). Tag pushed 00:03:18 KST, manifest digest sha256:11479ed3...,
  single-platform docker v2 manifest; release v0.17.0 created automatically 00:03:35 KST.
- Expected from local runs: latency as v0.16.0 (which met the latency criterion on every evaluated request);
  per-request floor misses 1.1 - 1.7 % of book requests (two near-tie next-sentence flips, one looping summary at
  k=1). Pass not guaranteed: the required share of requests above the floor is unknown.
- 2026-12-20 07:17: public leaderboard (updated 07:00:40 KST) lists **YunS at rank 29 of 30** - v0.17.0 is the
  team's first passing submission (none of v0.13.0 - v0.16.0 was listed). The mail with the req/s has not been
  read yet. Next: speed without changing answers; any change keeps the guard off and the outputs of cand58.

## 2026-12-20 13:27 - 14:01: cand59 = v0.14.0 settings with the guard off (`c59_k1`)

Rules read 12-20: the final result is the LAST submission (12-18); token-wise dynamic compute (mid-layer eviction,
MLP skipping) allowed since 12-18. cand59 (sha256:d3e40236...) = HEAD code, AISC_PRUNE=0.33 (all tasks, sal),
AISC_RECHECK=0.3, AISC_LOOPGUARD_ON=0, AISC_ATTN_SP=0 - i.e. v0.14.0 (0.058 req/s, latency passed, ~30 % per-request
floor) minus the guard that failed v0.16.0.

`c59_k1`: 0 errors, 0 tracebacks, 1661 s x 1340 MHz = 2.23 G-cycles (cand58 2.77 - 3.19), ttft/est p50 0.74,
max 4.21 (cand58 6.7 - 7.2), TPOT p50 124 / max 188 ms (cand58 ~50 / 155), acc 0.874 = 1.015 x `bk_c37_k1`,
0 requests below 0.6 x. As before, the local sample tasks are those the selection was tuned on, so the
per-request floor on hidden tasks is not predicted by this run. Independent reviewer agent asked for a verdict
(user's instruction: every candidate is judged by a separate reviewer from the submission history).
Note: latefill (MLP skip of far rows in layers >= S) was built and rejected on 12-07 (S=20: 1 of 5 summaries
collapsed into a loop; -14 % prefill at S=24, -22 % at S=20).
- InfiniteBench check of cand59 as shipped (`results/iblab/fullsrv_c59.jsonl`, 123 requests, 0 errors, 907 s), as the
  reviewer agent asked: MC 3 / 47 below 0.6 x (6.4 %), QA **21 / 76 (27.6 %)**, while the two exact runs full_a /
  full_c differ by 0 / 123. Reviewer (re-checked the jsonl): 9 QA answers lost against 1 gained (gold string in
  the output: 28 vs 36 of 76; e.g. "Cyprus" -> "not named", "Nigeria" -> "Africa"), the rest verbosity. Verdict:
  **do not submit cand59** (pass chance ~5 %); task-dependent selection breaks whole-book fact questions; v0.14.0
  very likely failed from guard and selection together. Speed must come from approximations shared by all
  requests of a book (like the sparse prefill) or exact speed-ups.
- Calibration: the same InfiniteBench check on cand58 (= v0.17.0, passed the evaluation; `fullsrv_c58.jsonl`,
  0 errors, 1309 s): MC 0 / 47 below 0.6 x, QA 4 / 76 vs full_a and 6 / 76 vs full_c (5 - 8 %), 46 / 47 MC outputs
  identical. So this profile was tolerated by the evaluation; cand59's (MC 3 / 47, QA 21 / 76) is far outside it.
  Gate for new candidates: no worse than cand58 on this set and on the book benchmark.

## 2026-12-20 14:52 - 15:57: cand60 = cand58 + late-layer fill S=24 (`AISC_FILL=24`)

Image `aisc2627:cand60` (sha256:a7c5f2c4..., test image `FROM cand58` + `ENV AISC_FILL=24`; MLP and attention
read-out of layers >= 24 skipped for prefill rows >= 4096 tokens before the prompt end; log confirms fill and
sparse SP=8 both active).

| | cand58 (v0.17.0, passed) | cand60 |
|---|---|---|
| InfiniteBench MC below 0.6x (vs full_a / full_c) | 0 / 0 of 47 | 0 / 0 of 47 |
| InfiniteBench QA below 0.6x | 4 / 6 of 76 | 7 / 8 of 76 |
| InfiniteBench QA mean vs full_a | 97.5 % | 104.6 % |
| InfiniteBench run time (3 concurrent) | 1309 s | 1142 s (-13 %) |
| book k=1: G-cycles | 3.09 / 3.12 | 2.71 (-12 %) |
| book k=1: ttft/est max, <=6x | 6.75 / 7.16, 91 / 87 % | 5.25, 100 % |
| book k=1: below 0.6x vs bk_c37_k1 | 3 / 3 | 2 (next/141/2, sum/14/0 loop 0.08) |
| book k=1: loops | sum/14/0 | sum/14/0 |

0 errors, 0 tracebacks, peak 22,173 MiB. Sent to a fresh reviewer agent.
- Reviewer verdict on cand60 (fresh agent): pass chance ~50 - 60 % vs ~75 % for cand58; extra rule risk 20 - 35 %
  (the 12-19 Q&A item describing exactly this method is unanswered; position-only skipping might be read as layer
  pruning). Worse tail: 4 blank answers changed (one entity swap "Benji" for "Kingsguard"), QA misses include real
  fact changes (names, a date) where cand58's are mostly verbosity. Expected 0.051 - 0.054 req/s if valid. Submit
  only as an experiment, never leave it as the last submission without a Q&A "yes" and a pass mail. Asked for:
  86-summary collapse test, instruction-before-document probe, a real build-arg image.
- **cand61** (sha256:0c02f720...) = cand58 build args + new `AISC_FILL_DEFAULT=24` (Dockerfile ARG). latefill.py:
  enabled only for a positive S; chunks starting before `AISC_FILL_HEAD` (2304) run all layers (an instruction
  placed before the document keeps every layer); docstring corrected (the layer forward has no fallback).
  Queued (`scratchpad/chain_c61.sh`): 86 summaries alone on cand61, then on cand58 (`results/iblab/fullsum_*`).
- `c60_k1b` (repeat, 16:00 - 16:40): 0 errors, 2222 s x 1183 MHz = 2.63 G-cycles, ttft/est max 5.31 (100 % <= 6x),
  TPOT max 128 ms; below 0.6x vs bk_c37_k1: 3, all next-sentence (51/0, 48/2, 141/2; 48/2 new), no summary loop
  (book 14 fine this time). Q&A 12-20 17:29: both 12-19 questions on token-wise skipping still unanswered.
- 86 summaries alone (`scratchpad/reqs_sum86.pkl`, max_tokens 1200, 3 concurrent, complete prompts; references =
  exact images' summaries in `c10_all86_k3`, `c11_all86_k3`, `c10_all86_k2.2`, `c11_all86_k2.2`, floor vs their min):

  | | mean | loops (40-char block >= 5x) | below 0.6x | run time |
  |---|---|---|---|---|
  | cand58 (`fullsum_c58`) | 0.3415 | 3: books 1 (0.08), 56 (0.06), 79 (0.19) | 1 (book 1) | 6805 s |
  | cand61 (`fullsum_c61`) | 0.3423 | 4: books 12 (0.15), 56 (0.07), 102 (0.09), 112 (0.14) | 3 (12, 102, 112) | 6364 s |

  Book 56's exact references are low too (not below the floor). Sent to a fresh reviewer agent.
- Reviewer verdict on cand61 (fresh agent): pass ~50 - 60 % vs ~70 - 80 % for a cand58 re-run, rule risk 15 - 25 %
  (eviction-class methods explicitly allowed 12-18; the 12-19 question on exactly this method unanswered). Exact
  runs loop on the same books (54, 56 always, 79 mostly); cand61 adds 3 new loops, cand58 1 - not significant at
  this size. Recommendation for 12-21: submit cand61 as an experiment only if the shipped image passes a k=1 book
  run (0 errors, <= 3 below the floor); otherwise re-submit cand58 (measures its evaluation variance). Never leave
  cand61 as the last submission without a Q&A yes and a pass mail. Gate run `c61_k1` started.
- Gate `c61_k1` (shipped cand61 image, 20:33 - 21:14): **passed** - 0 errors, 0 tracebacks, fill active, peak
  22,156 MiB, 2231 s x 1172 MHz = 2.61 G-cycles (cand58 3.09 / 3.12), ttft/est max 5.46 (100 % <= 6x), TPOT max
  144 ms; 2 below 0.6x vs bk_c37_k1 (next/51/0, next/141/2 - both known), no summary below the floor.
- Repeat of the 86 summaries on cand61 (`fullsum_c61b`): identical to the first run (same loops 12, 56, 102, 112;
  same 3 below the floor) - same order and concurrency give the same batches, so the run is deterministic and a
  plain repeat measures nothing; the cand58 repeat was stopped. `ib_lab.py` got `SEED=<n>` (shuffled order);
  `chain_sum3.sh` runs both images with SEED=7 (`fullsum_c61s7`, `fullsum_c58s7`).

## 2026-12-21 00:42: v0.18.0 = cand61 pushed (user: "ㅇㅇ cand61 제출해")

- Image `aisc2627:cand61` (sha256:0c02f720...) = cand58 build args + `AISC_FILL_DEFAULT=24`; patch code in the image
  checked identical to this commit (md5 of latefill.py / __init__.py). Tag pushed 00:42:48 KST, manifest digest
  sha256:98768b45..., single-platform docker v2 manifest; release v0.18.0 created 00:43:07 KST.
- An experiment, not a final candidate: reviewer pass estimate 50 - 60 % (cand58 re-run 70 - 80 %), rule risk
  15 - 25 % (12-19 Q&A on this method unanswered). Not to be left as the last submission without a pass mail and a
  Q&A yes. If it fails, the next slot re-submits cand58 or a better validated candidate.
- 86 summaries in shuffled order (SEED=7; 23:27 - 02:59): cand61 `fullsum_c61s7` mean 0.3452, loops on books 52, 56,
  22, below the floor 2 (52, 22); cand58 `fullsum_c58s7` mean 0.3412, loops 42, 79, 140, 56, below 2 (42, 140).
  Over both orders: below the floor cand61 5 / 172, cand58 3 / 172; the looping books change with the order for
  both images (each run hits other books) - the late fill adds no clear loop excess. Summaries below the floor
  are ~2 - 3 % for both, and cand58 passed the evaluation with that.

## 2026-12-21 03:45 - 06:20: cand62 = cand61 with S=20 (`AISC_FILL_DEFAULT=20`, sha256:261f78e4...)

| | cand58 | cand61 (S=24) | cand62 (S=20) |
|---|---|---|---|
| InfiniteBench MC below 0.6x (cand61 column = cand60 data, no head exemption) | 0 / 47 | 0 / 47 (cand60) | 0 / 47 |
| InfiniteBench QA below 0.6x (full_a) | 4 / 76 | 7 / 76 (cand60) | 8 / 76, QA mean 88 % |
| book k=1 G-cycles | 3.09 / 3.12 | 2.61 | 2.54 (2002 s x 1268 MHz) |
| book k=1 ttft/est max | 6.75 / 7.16 | 5.46 | 4.65 |
| book k=1 below 0.6x | 3 / 3 | 2 | 3 (next 48/2, 141/2, sum 40/0); summaries 0.926 x |
| 86 summaries: mean, loops, below the floor | 0.3415, 3, 1 | 0.3423, 4, 3 | **0.332, 6, 5** (books 1, 4, 12, 48, 139) |

S=20 repeats the 12-07 finding: summaries degrade (mean -3 %, 5 of 86 below the floor). Sent to a reviewer agent.
- Reviewer verdict on cand62: **reject S=20** - ~3 % over S=24 (within run noise) for about twice the summary
  failures (5 / 86, Fisher p ~ 0.08 vs cand58) and real fact losses on InfiniteBench QA (gold present 30 / 76 vs
  35 - 36); pass ~25 - 35 %. Keep S=24 only if the v0.18.0 mail shows a pass at >= ~0.051 req/s; 12-22: if it
  passes, re-submit cand61 (measure its evaluation variance) or another candidate through the same gates; if it
  fails, re-submit cand58 and drop late fill at every S. Note: the cand61 InfiniteBench column above is cand60's
  data; shipped cand61 on InfiniteBench queued (`fullsrv_c61`).
- Shipped cand61 on InfiniteBench (`fullsrv_c61`, 06:50 - 07:09): 0 errors, MC 0 / 47 below 0.6x, QA 8 / 76 (full_a)
  and 9 / 76 (full_c), QA mean 105 %; cand58 4 / 6, cand60 7 / 8.
- 07:45: leaderboard (regenerated 06:38 KST) lists **YunS at rank 30**, above "Cache Me If You Can", which ranked
  above our 0.0492 before -> our best rose, i.e. v0.18.0 very likely passed with a higher score (mail not yet read).

### 12-21 21:39 KST: Q&A answers on token-wise skipping
- 12-19 question (skip some in-layer ops token-wise during prefill): answered "토큰별 동적 연산 최적화에 해당하므로 허용합니다", provided the original weights and static structure are kept. latefill (cand61 / v0.18.0) is therefore covered by an explicit ruling.
- 12-19 three-part question: all three allowed within the rules.
- Eval CPU: no core limit or affinity; nodes are independent.
- v0.18.0 result mail has not been pasted yet; leaderboard (21:36) does not list YunS in the top 30.
- 12-21 21:43 Q&A: only the final (last) submission counts; if it fails accuracy or SLO, the final result is Fail (no fallback to an earlier pass).

## 2026-12-21 06:36 (pasted 12-22 00:40): v0.18.0 result mail
- v0.18.0 = cand61: **평가 완료, 0.0499 req/s**, new team best (v0.17.0 was 0.0492, +1.4 %). The next team up (레거시끼얹는중) is at 0.0501.
- The mail gives no pass percentages; a "평가 완료" score that becomes the new best means a valid pass (same format as v0.17.0).
- Latefill S=24 therefore passed the hidden evaluation once, and the Q&A of 12-21 explicitly allows it. The gain is below the ~0.051 the reviewer set as the bar to keep S=24.

## 2026-12-22 01:14: v0.19.0 = cand61 re-submitted unchanged (user: "어 너가 ㄱㅊ다고 생각하는거 승인함 제출하셈")
- Reviewer verdict (fresh agent): push cand61 again, unchanged. Its +1.4 % gain in the evaluation may be noise, since the evaluation's run-to-run variance has never been measured. Two passes would make it a safe final. cand62 is not worth a slot (about +0.3 % expected, worse summaries). The "≥ 0.051" bar is replaced by "choose the final by the number of evaluated passes".
- Same image and manifest digest as v0.18.0 (sha256:98768b45..., single-platform docker v2). Tag pushed 01:14:18 KST; release v0.19.0 created 01:14:35 KST.
- Plan for 12-23: if cand61 passes within about ±1 %, it becomes the default final, and further slots go only to candidates with a large local speed-up (≥ 25-30 % less work) that pass the same gates. If it fails or moves by more than about 2 %, re-submit cand58 to measure its variance. The last two slots (01-01 and 01-02) are reserved for the chosen final image.

## 2026-12-22 07:53 (pasted 12:35): v0.19.0 result mail
- v0.19.0 = cand61 re-run (same digest as v0.18.0): **평가 완료, 0.0497 req/s** (team best stays 0.0499; next team up 0.0501).
- cand61 has passed twice: 0.0499 and 0.0497 (-0.4 %). So the evaluation's run-to-run variance is about 0.4 %, and cand58 → cand61 (0.0492 → ~0.0498, +1.2 %) is a real but small gain.
- Per the reviewer's plan, cand61 is the default final. Further slots only for candidates with a large local work reduction (≥ 25-30 %) that pass the same gates; 01-01 / 01-02 reserved for the final image.

## 2026-12-22 13:30: where the evaluation score is lost (tail of `c61_k1`)
- The organizers' client is open-loop (Poisson arrivals): req/s = N / (last done - start). The arrival span is fixed, so only the backlog left at the end of loaded stages counts. That is why an 11 % local work reduction (cand58 → cand61) showed up as only +1.2 % in the evaluation.
- In `c61_k1` (server.log, 12:03 - 12:14, 35 requests still waiting) the drain is strictly serial, one book at a time, about 95 s per book:
  - prefill of the next book runs alone (~55 s);
  - the summary decode then runs alone (R = 1, ~23 tok/s, ~40 s) with KV at 50 - 80 %, so the next book (100 - 190k tokens) does not fit beside it;
  - the siblings follow from the prefix cache.
  The same effect was measured on 12-07: 16 % of the S2 time was single-stream decode with the next book blocked. Soft admission (12-07) only helps when the next book fits, so it did not help here.
- Idea, a "different kind" of speedup: **prefill ahead into the host cache**.
  - While a summary decodes, prefill the next book chunk by chunk, write its K/V blocks to the host KV offload (191 GiB) and free them on the GPU.
  - Only the blocks the sparse far-context prefill reads stay resident: head 1024, recent 4352 + margin, and the sampled far blocks.
  - When the decode ends, reload the book (~3 GiB at fp8 for 190k tokens, well under a second over PCIe) and continue.
  - If prefill and decode overlap fully, this saves up to ~40 % of every serial drain cycle.
  - Open questions:
    - the stride-8 sampling phase rotates (`st["uses"] % SP`), so the far blocks read change from chunk to chunk;
    - the vLLM 0.34 offload connector API;
    - GDN recurrent state checkpoints;
    - TTFT accounting.
  - Outputs stay identical to cand61 if the same blocks are read.
- Earlier attempts at the same serial drain:
  - softadmit (12-07): the next book is admitted while it partly fits; 0 ± 1 % in S2.
  - mixstep: a prefill chunk rides along every decode step.
  - cpuattn (12-16): the decode attention of finished prompts runs on the CPU over the host KV, so the book leaves the GPU pool. Exact, but no gain on the local 18 threads, and summary TPOT rose to 227 - 348 ms (6×), which is risky against a limit of 10× the baseline TPOT.
  - New fact (Q&A 12-21): the evaluation container has no CPU core limit. cpuattn could be faster there, but the TPOT risk cannot be measured locally.
- Prefill-ahead keeps the decode on the GPU, so TPOT behaves as in the normal overlap regime that has already passed. It differs from softadmit in that the next book no longer has to fit.
- Next step: feasibility check in vLLM 0.34 (offload connector store/free/reload of a running prefill, and which far blocks the stride-8 sampling reads per chunk).
- Feasibility agent verdict (12-22 14:00):
  - **Prefill-ahead is not worth building.** It would take 6 - 8 days, and the expected gain is ~1 - 2 % of the score.
  - A summary needs ~540 decode steps, but a book prefill has only ~87 chunk steps for them to ride on.
  - A decode row riding on a prefill step saves only the shared weight read (15 - 29 ms of 56 ms, mixstep 12-16).
  - attn_seg samples per token, so every chunk reads every far block. Freeing them would need a compact copy or block sampling, and either changes the outputs.
  - Re-admission from the host store fails because GDN states are kept only at the prompt end and the junction.
  - My 40 % estimate wrongly assumed the decode would run for free alongside the prefill. Dropped.
- Consequence: exact scheduling levers are exhausted at the 1 - 2 % level. A top-10 score needs an approximation that cuts the work of every request by about 25 %, as prompt selection does (cand59: 2.23 vs 2.77 - 3.19 G-cycles).

## 2026-12-22 14:30: reviewer on the experiment slots; cand63 built
- Reviewer (fresh agent): **12-23 = cand59 unchanged, as a measurement**. Rationale:
  - all three guard images failed the per-request floor at similar rates (30 / 35 / 33 %), so the evaluations neither convict nor clear selection;
  - the only evidence against selection is InfiniteBench QA;
  - estimated pass 10 - 25 %; 0.055 - 0.058 req/s if it passes;
  - it cannot affect the final.
  - If it fails, the reported pass share decides: ≥ 85 % → build a milder selection; < ~75 % → selection is dead.
  - A risky image may become the final only with ≥ 2 (ideally 3) passes of the same digest; otherwise the final stays cand61.
- cand63 (sha256:91a396c9...) = cand61 + AISC_PRUNE=0.5 (all tasks, sal) + AISC_RECHECK=0.3. The AISC env differs from cand61 only in PRUNE / PRUNE_ONLY / RECHECK. Gates started (`scratchpad/chain_c63.sh`, log `results/chain_c63.log`): InfiniteBench `fullsrv_c63` → book `c63_k1` → 86 summaries `fullsum_c63`.
- `fullsrv_c63` (InfiniteBench, 14:3x - 14:56): MC 1 / 47 below 0.6x, **QA 12 / 76 (15.8 %)** against both references. For comparison: cand58 4 - 6, cand61 8 - 9, cand59 21. So halving the selection (0.33 → 0.5 kept) roughly halves the QA damage, but cand63 still **fails the gate** "no worse than cand58". The chain continues (book k=1, 86 summaries) for data. cand63 is not a 12-24 candidate unless cand59's evaluation result says the hidden tasks tolerate selection.
- `c63_k1` (book k=1): 0 errors, 2076 s (cand61 `c61_k1` 2230 s), acc 1.009 x bk_c37, **0 below the floor**, ttft/est max 7.25, TPOT p50 150 / max 193 ms. Sample tasks tolerate selection as before; InfiniteBench QA does not. 86 summaries `fullsum_c63` running.
- `fullsum_c63` (86 summaries alone): 0 errors, **0 / 86 below 0.6x** vs `fullsum_c61`, mean 0.354 vs 0.342 (103 %), run **4682 s vs 6364 s for cand61 (-26 %)**. So cand63 passes the book and summary gates and fails only InfiniteBench QA (12 / 76 vs 4 - 9). Whether that matters depends on the hidden tasks, which the cand59 evaluation would measure.
- `fullsum_c63s7` (shuffled order): lost. The machine or session restarted during the run (no container, no output). The scheduled 12-23 00:03 push of cand59 never ran for the same reason, so the 12-23 slot went unused.

## 2026-12-24 00:18: v0.20.0 = cand61 again (user: "제일 성능 높은걸로 제출해")
- The user stopped the cand59 push and asked for the best-performing image, so the image with the highest evaluated score went out: cand61 (0.0499 / 0.0497), same digest sha256:98768b45... Tag pushed 00:18:16 KST, release v0.20.0 at 00:18:38 KST. This is cand61's third evaluation.
- User, right after: a top-10 rank is required; I am to decide, check the Q&A and the leaderboard, and implement whatever makes it possible.
