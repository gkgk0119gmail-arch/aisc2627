# CachedAttention (AttentionStore) — arXiv 2403.19708 (Gao, He, ... Zuo; NUS / SJTU / Huawei Cloud, 2024)

"Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention"

## Problem
Multi-turn chat recomputes the KV of all historical tokens every turn (up to 99% of prefill cost on ShareGPT).
Keeping KV in HBM across turns does not scale (LLaMA-65B fills 190 GB HBM in 14 s), so the KV has to live in
host memory / disk, and the paper is about hiding the access cost of those slower tiers.

## Key idea / mechanism
- **AttentionStore = hierarchical KV cache**: HBM (execution + small read/write buffers) → host DRAM → SSD, managed in
  blocks (vLLM-style allocator). Eviction/fetch granularity is a whole session (all-or-nothing reuse).
- **Layer-wise pre-loading (host→HBM)**: a dedicated read CUDA stream loads layer *l+1*'s KV while layer *l* computes.
  A reserved HBM *read buffer* lets loading start while the previous job is still running. Overlap is imperfect when
  `T_load·L_hist > T_prefill·L_new` (transfer of history longer than prefill of new tokens); the buffer needed to hide
  the gap is `S_buf = B·(T_load·L_hist − T_prefill·L_new)` with B = PCIe bandwidth.
- **Asynchronous saving (HBM→host)**: a write stream saves the prefill-generated KV layer by layer during decode, and
  decode-generated KV layer by layer each step; a write buffer absorbs KV not yet written when the job finishes.
- **Scheduler-aware fetching (disk→host)**: look-ahead window over the job queue (`L_pw = C_mem / S_kv`); sessions of
  waiting jobs whose KV is on disk are prefetched into host memory before they are scheduled.
- **Scheduler-aware eviction (host→disk→out)**: look-ahead eviction window `(C_mem + C_disk)/S_kv`; KV of jobs that
  are already in the queue is exempt; evict the item furthest from the queue head (tail first). Beats LRU/FIFO
  because it uses *future* access info.
- **Positional-encoding-decoupled truncation**: KV stored *before* RoPE is applied; re-embedded on load, so context-
  window truncation can be done directly on stored KV without invalidating it (RPE models only).
- Measured constants (4×A100, PCIe Gen4): ~26 GB/s effective H2D; loading 5 GB of KV for 2K tokens of LLaMA-65B
  takes 192 ms vs 360 ms to prefill them — i.e. even raw loading already beats recompute by ~2× for a 65B model.

## Results claimed
- ShareGPT (9K sessions, 5.75 turns avg, Poisson λ=1/s), 4×A100-80GB, 128 GB DRAM, 10 TB SSD, LLaMA-13B/65B/70B,
  Falcon-40B: hit rate 86/71/89/90%; TTFT −85/−61/−87/−86%; prefill throughput 6.8×/2.6×/7.8×/7.2×;
  end-to-end GPU time 4.0×/1.9×/3.3×/3.4×; cost −70/−43/−66/−68%.
- Pre-loading ablation (LLaMA-13B, 1K hist / 100 new): no read buffer −35% prefill time; 15-layer buffer −61% (fully hidden).
  Async saving: −13…15% total execution time. Scheduler-aware eviction: hit rate 86% vs LRU 58% / FIFO 48% (128G/10T);
  with CA 99.6% of hits are DRAM hits. HBM-only caching has ~0% hit rate; HBM+DRAM only 2–19%.
- Decoupled PE: PPL within 0.02 of recompute; naive KV truncation with embedded PE → PPL > 10³.

## Applicability to AISC
Mapping: "session" ↔ book, "historical tokens" ↔ book text (99.8% shared prefix, 71k–209k tok), "new tokens" ↔ the
220–320-token unique suffix. We already get the cheap part (reuse while in HBM) from vLLM prefix caching.
- **Sizes**: KV/token 32 KiB BF16, 16 KiB FP8 (8 attention layers). A 200k book ≈ 3.2 GiB FP8; one attention layer of
  it ≈ 400 MiB. GPU KV = 5.5 GiB = 349k tok ≈ 2 books (2.9 books at the 120k mean, 1.7 at 2×200k).
  Host 512 GiB would hold ~150 books; the whole sample (10 books, ~1.2M unique tok ≈ 19 GiB FP8) fits in host with
  room to spare → **no disk tier, no host-side eviction policy needed**; only GPU→host placement matters.
- **Load vs recompute**: 3.2 GiB / 25 GB/s ≈ 0.13 s vs 40–60 s of A100 prefill → ~300–450× cheaper. Per-layer H2D is
  ~16 ms, trivially hidden behind the GDN layers / chunked prefill of the suffix. The paper's imperfect-overlap
  condition does hold for us (`0.13 s load > ~0.1 s suffix prefill`), but the residual gap (~30 ms) is irrelevant vs
  TTFT SLOs of tens of seconds; a read buffer is unnecessary.
- **Does host offload buy anything beyond 2 GPU-resident books?** On the sample workload, no: a book is "live"
  (prefill 45 s + 5 queued requests + ~55 s of decode) for ~1.5–2.5 min and books arrive every ~55 s, so 2–3 live
  books is typical, and our v1 run already hit the 5/6 = 83% prefix-hit ceiling. It buys **insurance**: when a 3rd/4th
  book arrives early (Poisson burst) or load is higher than the sample, a GPU eviction of a live book costs one
  40–60 s re-prefill per remaining request (up to 5 → 200–300 s of GPU time + HOL blocking) without offload, vs
  0.13 s/request with it. Cost is a few GiB of pinned host RAM and D2H traffic (3.2 GiB per book, async).
- **Scheduler-aware eviction** maps to: never evict GPU blocks of a book that still has requests in the waiting queue;
  prefer evicting books that have already received 6 requests (use as priority, not a hard rule). vLLM's LRU over
  freed blocks is close to this in practice because a book's 6 requests arrive within ~1 min.
- **Decoupled positional encoding**: not needed. Our prefix always starts at position 0 and is never truncated, so
  vLLM's hash-matched blocks already carry the right RoPE.
- **Mamba/GDN state (24 layers, ~48 MiB fp32 per sequence per checkpoint) is NOT covered** — the paper is pure
  Transformer. Whether vLLM's native CPU offload moves the mamba kv-cache group as well as attention blocks must be
  verified; if it only moves attention KV, a host "hit" still misses on the GDN group and the request is a full miss.

## Concrete action items
1. Enable `--kv-offloading-backend native --kv-offloading-size 32` (GiB; ~10 books FP8) on the cand1 config and
   re-run `bench.sh` at TIME_SCALE=3 **and** at a denser schedule (e.g. TIME_SCALE=2 or arrivals compressed to
   ~35 s/book) to create evictions. Expected: no change on the sample (already at the hit ceiling); large TTFT-tail
   gain under bursts (miss cost 45 s → <1 s). Cost: pinned host RAM, startup time, async copy engine usage.
2. Verify in the vLLM v0.34.0 source (`OffloadingConnector` / `kv_cache_groups`) that mamba state blocks are offloaded
   and restored together with attention blocks for hybrid models; test with a forced-eviction micro-benchmark
   (3 books > 349k tok, then re-send book 1) and check `prefix_cache` hit counters and TTFT.
3. If the native backend does not handle the hybrid group, fall back to a book-level policy in the plugin: keep GPU
   LRU, but pin blocks of books with queued requests (cheap scheduler hook) — the CachedAttention eviction rule.
4. Do not implement layer-wise prefetch or read buffers ourselves; the 0.13 s load is already negligible.

## Rule / risk check
- No model change, no weight quantization, no draft model, no response cache: KV offload is pure systems work → OK.
- UVM/managed-memory ban: native offload uses explicit pinned-buffer `cudaMemcpyAsync`, not UVM → OK (unlike our
  embedding UVA view, which is the open question).
- Accuracy: bit-exact KV copy, no numeric change. Risk is purely functional (hybrid model support, startup memory
  for pinned buffers, 24 GiB GPU cap must still hold with the offload backend's staging buffers).
