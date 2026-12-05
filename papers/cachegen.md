# CacheGen — arXiv 2310.07240 (Liu, Li, Cheng, ... Jiang; UChicago / Microsoft, SIGCOMM '24)

"CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving"

## Problem
Reusing a long context's KV only helps if the KV is already in local GPU memory; fetching it over a network
(single-digit Gbps between cloud servers) can take longer than re-prefilling. CacheGen shrinks the *transmission-time*
size of KV (not the GPU-resident size) and adapts per chunk to bandwidth so TTFT stays inside an SLO.

## Key idea / mechanism
- Three empirical insights on KV tensors: (1) token-wise locality — deltas between nearby tokens in the same layer /
  channel have 2.4–2.9× lower variance than raw values; (2) shallow layers are far more sensitive to loss than deep
  layers; (3) grouping values by (layer, channel) lowers entropy much more than grouping by token.
- **Encoder**: split tokens into groups of 10; the first token is an *anchor* (kept at 8-bit); the other 9 are stored as
  deltas to the anchor. Deltas are quantized with layer-group-dependent bin sizes (first/middle/last third of layers:
  0.5 / 1 / 1.5 by default — coarser deeper). Then lossless arithmetic coding with a separate symbol distribution per
  (layer, channel), profiled offline per model. GPU CUDA AC decoder; decode of chunk *i−1* pipelined with transfer of *i*.
- **Streaming**: context pre-split into 1.5K-token chunks, each pre-encoded at several quality levels (done offline,
  ~200 ms). At fetch time, per chunk: measure throughput of the previous chunk; if recompute-from-text fits in the
  remaining SLO budget, send text and let the LLM recompute that chunk; else pick the highest-quality encoding whose
  size/throughput fits. Chunks decode independently, so mixed levels / text chunks concatenate into one KV.
- Explicit **loading-time model** (Fig. 2, §5.3, Alg. 1): TTFT = size(KV, level)/bandwidth + prefill(new tokens),
  compared with prefill(all tokens). Loading wins when `size / BW < T_prefill(context)`; CacheGen reverts to text when
  the context is < ~1K tokens, and its own gains over plain 8-bit quantization shrink above ~20 Gbps (Fig. 11) because
  both transfer fast enough.

## Results claimed
- Mistral-7B / Llama-34B / Llama-70B (long-context finetunes), 662 contexts of 1.4K–16K tokens (LongChat, TriviaQA,
  NarrativeQA, WikiText), A40 GPUs, 3 Gbps link: KV size 3.5–4.3× smaller than uniform quantization at equal quality;
  TTFT 3.2–3.7× lower than quantized KV, 3.1–4.7× lower than text+recompute; vs lossless-ish 8-bit KV still
  1.67–1.81× lower TTFT. Quality loss ≤2% accuracy, <0.1 F1, <0.1 PPL (Table 1: 8-bit 622 MB/acc 1.00 → CacheGen 176
  MB/acc 0.98).
- SLO violations under bandwidth traces 0.1–10 Gbps: 81% → 8% at a 1 s SLO; decoding overhead negligible.
- Admits: on high-end GPUs with low bandwidth it may not beat text; no results on free-form generation or summarization.

## Applicability to AISC
- **Bandwidth regime is wrong for us.** Our "network" is PCIe Gen4 x16 ≈ 25 GB/s = 200 Gbps, an order of magnitude above
  where CacheGen itself says compression stops mattering (>20 Gbps). A 200k-token book is ~3.2 GiB in FP8 → 0.13 s to
  load from host vs 40–60 s to re-prefill on the A100. Break-even bandwidth from the paper's own model:
  `3.2 GiB / 45 s ≈ 75 MB/s`. Even an NVMe tier (2–5 GB/s → 0.7–1.6 s) would be ~30–60× better than recompute, so
  there is nothing for compression to recover. Entropy coding would also add a GPU decode pass we do not need.
- **Lossiness vs our rule (≥95% mean, ≥60% per request).** We already spend part of the margin: FP8 KV measured mean
  ratio 0.993 vs BF16 with one summary request at 68–75% of its BF16 ROUGE. CacheGen's layer-wise delta quantization is
  a second lossy stage on top (its ≤2% drop was measured on short-answer QA at ≤16K tokens, never on ROUGE
  summarization or 100k+ contexts). Stacking it is an unquantified accuracy risk with zero latency upside here → reject.
- **What transfers:** (a) the decision rule "load if size/BW + prefill(new) < prefill(all)" — for us this is ~0.13 s vs
  45 s, so host-cached KV should *always* be loaded, never recomputed; (b) chunk-granular fallback (recompute only the
  missing chunks) is exactly what vLLM block-level prefix caching does when a partial prefix hits; (c) layer-sensitivity
  insight (shallow layers fragile) is consistent with keeping FP8 uniform rather than going mixed-precision.
- **Where it could matter:** only if KV ever had to cross a network (multi-node) — not our single-A100 setting. LMCache
  ships CacheGen as its `cachegen` remote serializer; it is not used for the local CPU tier.
- **Mamba/GDN state (~48 MiB/seq fp32 per checkpoint) is not covered**; CacheGen's delta/AC model assumes per-token
  attention KV. Not applicable to the 24 GDN layers.

## Concrete action items
1. None to implement. Record the loading-time model in DESIGN.md as the justification for "host KV hit → always load,
   never recompute" and for not adding any compression tier (PCIe ≫ break-even bandwidth).
2. If a connector is used (LMCache), keep `remote_serde`/compression off; local CPU backend only, raw FP8 blocks.
3. Optional sanity measurement: `cudaMemcpyAsync` pinned H2D of a 3.2 GiB buffer on the eval box to confirm ≥20 GB/s;
   if it is much lower (e.g. x8 slot), the break-even still holds by >100×.

## Rule / risk check
- Not a rule violation per se (KV compression ≠ weight quantization), but it is lossy and stacks on FP8; the
  per-request 60% floor is already within ~8–15 points for the weakest summary requests → do not adopt.
- No gain to trade against that risk in a PCIe-local design.
