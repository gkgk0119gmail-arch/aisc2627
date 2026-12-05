# Efficient Memory Management for LLM Serving with PagedAttention (vLLM)

Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang, Stoica — SOSP 2023, arXiv 2309.06180.
Source read: full PDF (design §4, implementation §5, evaluation §6, ablations §7).

## Problem
Existing servers (FasterTransformer, Orca) store each request's KV cache as one contiguous tensor sized for the
maximum sequence length. Reserved-but-unused slots, internal fragmentation and allocator (buddy) external
fragmentation leave only 20.4–38.2 % of KV memory holding real token state (Fig. 2), so the batch size, and with it
throughput, is memory-bound. Contiguous layout also forbids KV sharing across sequences (parallel sampling, beam
search, shared prefixes).

## Key idea / mechanism
- **PagedAttention**: the KV cache of a sequence is split into fixed-size blocks of B tokens; blocks live anywhere in
  GPU memory; the attention kernel fetches blocks through a per-request *block table* (logical block → physical block,
  #filled). Attention is computed block-wise (Eq. 4), one warp per block for coalesced reads.
- **KV cache manager** = OS virtual memory: physical blocks allocated on demand as tokens are generated; waste is
  bounded to < 1 block per sequence. Reference counts on physical blocks + **copy-on-write** at block granularity give
  sharing for parallel sampling (prompt blocks shared), beam search (dynamic tree sharing) and **shared prefix**
  (§4.4: provider pre-stores the prefix's physical blocks, user requests map their logical blocks onto them; only the
  task input is prefilled). All or nothing: a request either holds all its blocks or none.
- **Scheduling (§4.5)**: iteration-level FCFS; prefill tokens of new requests and the latest token of decoding
  requests are concatenated into one flat input per step. When blocks run out, *the latest-arrived* running sequences
  are **preempted all-or-nothing** (sequence-group gang scheduling); recovery by **swapping** blocks to a CPU block
  allocator or by **recomputation** (the generated tokens are appended to the prompt and re-prefilled in one step).
  No new requests are admitted while preempted sequences exist. Swap space on CPU is bounded by the GPU KV pool.
- **Kernels (§5.1)**: fused reshape+block write, fused block read+attention (adapted from FasterTransformer, variable
  lengths in one batch), fused multi-block copy for COW. Primitives `fork`/`append`/`free`.
- Block size tradeoff (§7.2): too small → the kernel cannot use the GPU's parallelism when reading KV; too large →
  internal fragmentation and less sharing. Default B = 16.

## Results claimed
- Setting: OPT-13B/66B/175B and LLaMA-13B on A100 (1/4/8 GPUs), ShareGPT and Alpaca traces, Poisson arrivals,
  metric = normalized latency (e2e latency / output length) vs request rate.
- Basic sampling: 1.7–2.7× higher sustainable rate than Orca(Oracle), 2.7–8× than Orca(Max), up to 22× than
  FasterTransformer; 2.2×/4.3× more requests batched concurrently than Orca(Oracle)/Orca(Max) on OPT-13B.
- Parallel sampling saves 6.1–9.8 % (Alpaca) / 16.2–30.5 % (ShareGPT) KV memory; beam search 37.6–55.2 % / 44.3–66.3 %.
- **Shared prefix** (LLaMA-13B, WMT16 translation): 1.67× over Orca(Oracle) with an 80-token 1-shot prefix, 3.58× with a
  341-token 5-shot prefix — the gain grows with prefix length.
- Block size: 16–128 best on ShareGPT; 16–32 on Alpaca, larger blocks degrade when sequences are shorter than a block.
- PagedAttention kernel is 20–26 % slower than FasterTransformer's attention; irrelevant end-to-end.
- Recompute vs swap (Fig. 19): swapping is poor with small blocks (many tiny PCIe copies), recomputation cost is
  constant in block size; comparable for B = 16–64; recomputation is never more than 20 % slower than swapping.

## Applicability to AISC
- We run on exactly this system (vLLM v0.34.0, V1 engine), so the mechanism is given; what transfers is the *reasoning*
  about blocks, sharing and preemption under our constraints (single A100, 24 GiB cap, ~15–17 GiB weights,
  5.5 GiB FP8 KV = 349k tokens, Qwen3.5-9B with 24 GDN + 8 attention layers).
- **Our workload is the paper's shared-prefix case taken to the extreme**: 6 requests per book share 99.8 % of a
  71k–209k token prompt (unique suffix 220–320 tokens). The paper's 3.58× came from a 341-token prefix; for us a hit
  turns a 120k-token prefill into a ~300-token one, so prefix-cache residency is the dominant lever (measured hit rate
  ~83 % in v0_fp8kv; the misses are the first request of each book plus evictions).
- **Block size is forced on us**: the hybrid Mamba `align` mode raises the attention block to 576 (BF16) / 1088 (FP8)
  tokens to match the Mamba page. By the paper's analysis this costs ≤ 1 block (1088 tok × 16 KiB ≈ 17 MiB FP8) of
  internal fragmentation per sequence — ≤ 0.3 GiB at 16 sequences, acceptable — but it also means (a) prefix hits
  land only on 1088-token boundaries, so the tail of the shared book (< 1088 tok) plus the suffix is recomputed for
  every sibling, and (b) prefill chunks are split on 1088-token boundaries (see sarathi-serve.md).
- **Preemption is catastrophic for us, not a minor cost**: V1 recovers by recomputation only; preempting a 120k-token
  request means ~40–110 s of prefill again (1.3–1.9k tok/s locally). The paper's "latest request is preempted first"
  policy also makes the just-admitted sibling the victim. The KV pool already holds two books, so preemption only
  happens if a third book is admitted while two are decoding → admission control, not preemption, is the tool.
- **Swapping maps to our 512 GiB host RAM**: with 1088-token blocks (17 MiB each) PCIe transfers are large, i.e. the
  regime where the paper finds swapping cheaper than recompute. A whole book (120k tok FP8 ≈ 1.9 GiB) moves over
  PCIe 4 in ~0.1 s versus tens of seconds of prefill. This is the paper's CPU block allocator, now exposed in V1 as a
  KV-offloading connector — a potential second prefix-cache tier so that evicted books survive for late siblings.
- Normalized latency is not our metric, but the paper's observation holds: latency explodes once the arrival rate
  exceeds capacity; our arrivals end at 554 s and the QPS ceiling is ~0.108, so we are in the knee region and the
  controllable part is the backlog.

## Concrete action items
1. **Keep prefix caching on and verify residency** (`--enable-prefix-caching` is the default; our logs show ~83 % hit).
   Add a log/metric of `num_cached_tokens` per request so misses other than first-of-book are visible. Expected gain:
   each avoided miss saves a full book prefill (~30–60 s GPU time on A100). Cost: none.
2. **Admission control instead of preemption**: keep `--scheduler-reserve-full-isl` (default True: a request is admitted
   only if its whole prompt fits), and consider `--max-num-active-seqs` (≤ `--max-num-seqs 16`) or `--watermark` (e.g.
   0.05–0.1) so that a third book is never admitted into a two-book pool. Expected gain: zero recompute-preemptions
   (check `num_preempted` in server.log; v0 run showed Running 1 / Waiting 23 head-of-line blocking — that is admission,
   not preemption, and it is correct behaviour given the pool). Cost: slightly lower concurrency.
3. **Try KV offload to host as a swap/prefix tier**: `--kv-offloading-size <GiB> --kv-offloading-backend native`
   (CacheConfig in v0.34.0). With 512 GiB RAM, 64–128 GiB holds 30–60 books. Expected gain: siblings arriving after
   their book was evicted hit the CPU tier (reload ≈ 0.1 s/book) instead of re-prefilling. Risk: must confirm the
   native connector handles the hybrid Mamba KV groups (48 MiB linear-attention state per sequence) and FP8 blocks;
   test with `scripts/bench.sh` and compare prefix-hit rate and TTFT max.
4. **Block alignment awareness**: any token cap (`--max-num-batched-tokens`, `--long-prefill-token-threshold`) should be
   a multiple of 1088 (FP8) — v2_cap512 below the block size broke the chunk split (TPOT 23 s). Expected gain: no
   wasted budget per step.
5. **Do not fight the kernel**: the 20–26 % PagedAttention kernel overhead is irrelevant; with 8 attention layers out of
   32, attention is a small share of our step time. Spend effort on scheduling, not on attention backends.

## Rule / risk check
- No model change, no weight quantization: PagedAttention/prefix caching/offload do not touch weights. FP8 KV is a
  cache format (accuracy verified: ratio 0.993 vs BF16, 0 requests below 60 %).
- "No response cache": prefix KV caching stores intermediate activations, not responses; it is the standard vLLM
  feature and the baseline example already enables it. KV offload to pinned host memory is the same category.
- "No UVM cap bypass": KV offload uses explicit cudaMemcpy to pinned host buffers, not managed memory; the GPU pool
  stays at 5.5 GiB. Weights stay on GPU except the embedding table already in pinned host (open question to organizers).
- Risk: offload connector + hybrid Mamba + FP8 is a rarely-tested combination in v0.34.0; validate accuracy and
  `gpu_mem.csv` peak before adopting.
