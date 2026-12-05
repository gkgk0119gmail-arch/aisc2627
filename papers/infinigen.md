# InfiniGen — arXiv 2406.19707 (Lee, Lee, Seo, Sim; Seoul National University, OSDI '24)

"InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management"

## Problem
In offloading-based inference (FlexGen-style, KV cache lives in CPU memory), every decode step must stream the whole
KV cache over PCIe, which dominates latency (96.9% of block time for FlexGen). Eviction schemes (H2O) permanently drop
tokens and lose accuracy because attention patterns change across iterations, layers and queries.

## Key idea / mechanism
- **Keep the full KV pool in CPU memory; load only the KV entries that matter for this token at this layer.**
- **Speculation one layer ahead**: Transformer block inputs of consecutive layers are highly similar (cosine 0.89–0.97,
  due to residual stream + outlier channels). At layer *i−1*, multiply the attention input by a *partial* query weight of
  layer *i* (30% of columns) and a *partial* key cache of layer *i* (same columns, kept on GPU, ~15% of total KV) to get an
  approximate attention score; select tokens with `score > max − alpha` (alpha 4–5 → <10% of tokens on average, capped
  at 20%). Prefetch exactly those K/V rows for layer *i* from CPU while layer *i−1* finishes — the number of fetched
  tokens adapts per layer and per query.
- **Offline skewing**: Q and K weights are multiplied by an orthogonal matrix A (from SVD of a sample Q) so a few
  columns carry most of the dot-product magnitude; `Q̃K̃ᵀ = QKᵀ` exactly, but the partial-column approximation becomes
  far more accurate (OPT-6.7B without skewing collapses). This is a one-time modification of the model weights.
- **Pool manager**: when the CPU pool hits a user limit, evict by a counter (times prefetched) with halving on
  saturation; counter ≈ LRU in accuracy, FIFO is bad.
- Speculation starts at layer 1 (outliers appear after layer 0).

## Results claimed
- OPT-6.7B/13B/30B, Llama-2-7B/13B on RTX A6000 48 GB + 96 GB DDR4, PCIe 3.0 x16; FlexGen baseline with KV on CPU.
- Accuracy (5-shot lm-eval: COPA, OpenBookQA, WinoGrande, PIQA, RTE; WikiText-2/PTB PPL): matches full cache down to
  ~10% relative KV size; H2O and INT4 degrade below that. Llama-2-7B-32K PPL stays near full-cache at 32K context with
  only 64 retained tokens per step vs H2O diverging.
- Speed: OPT-13B, 1920 in / 128 out, batch 20: 1.63–32.9× faster than UVM / UVM+H2O / FlexGen / FlexGen+INT4 /
  FlexGen+H2O; up to 3.0× over the best prior KV-management method; only 1.52× slower than an "all on GPU" ideal
  where FlexGen is 18.5× slower. UVM page-faulting baseline: 2007 s vs ~60 s (prefill thrash).
- Speedup grows with sequence length (5.28× at 2048 vs saturating 1.9× for INT4) and batch size.
- Overheads: partial weights 2.5% of params, partial key cache 15% of KV on GPU; speculation cost negligible.

## Applicability to AISC
- **Partial-KV attention is NOT acceptable for us — say it clearly.** It changes the model's outputs: each decode step
  attends to <10–20% of the book. Evidence is on 5-shot classification / PPL at ≤32K tokens, none on ROUGE
  summarization of 100k–200k-token books, where coverage of the whole text is the task. Our rule is ≥95% mean /
  ≥60% per-request vs the BF16 baseline and FP8 already leaves some summaries at 68–75%; an unbounded approximation on
  top is not defensible. The offline Q/K skewing also rewrites model weights (mathematically equivalent, but it is a
  weight modification under a "no model change" rule) and would need a custom attention path in vLLM's hybrid
  FlashInfer backend. Reject the core mechanism.
- **The premise does not match our bottleneck either.** InfiniGen attacks per-step KV streaming because the whole KV
  lives on CPU. In our design the KV of *active* sequences stays in the 5.5 GiB GPU pool (349k tok ≈ 2 books); host
  memory is only a parking lot for *inactive* books. We load a book once per prefix hit (3.2 GiB FP8 → ~0.13 s at
  25 GB/s vs 40–60 s re-prefill), not every token, so there is no per-step PCIe traffic to shrink.
- **What does apply:**
  1. *Prefetch overlapped with the previous layer's compute* — the same layer-ahead overlap we would get from issuing
     H2D for attention layer *l+1* while GDN layers run; one book layer is ~400 MiB ≈ 16 ms, hidden with margin.
  2. *Host-side KV pool with explicit management, not UVM* — their UVM baseline (page faults, 30× slower) is a
     quantitative argument for explicit pinned copies (vLLM native offload) and against the UVM path the rules ban.
  3. *Pool eviction policy*: counter/LRU at book granularity; FIFO is the wrong choice. With 512 GiB host we never
     need to evict host entries for the sample (10 books ≈ 19 GiB FP8).
  4. *Observation that important-token count grows sub-linearly with length* — relevant only if a lossy fallback were
     ever allowed; it is not.
- **Mamba/GDN state is NOT covered**: the 24 GDN layers have a recurrent state (~48 MiB/seq fp32) with no per-token
  entries to select; InfiniGen's token-selection idea has no analogue there, and host offload of SSM states is not
  discussed in the paper. Flag as an open point for the hybrid-aware offload design.

## Concrete action items
1. Do not implement InfiniGen-style speculative/partial attention or weight skewing (accuracy rule, model-change rule,
   kernel engineering for a hybrid model, and no matching bottleneck).
2. Reuse the systems lessons in the offload design: explicit pinned host pool (native backend), book-level LRU/counter
   eviction, H2D issued ahead of the consuming layer. Expected gain: zero on the sample workload (hit ceiling already
   reached), large under bursts (miss cost 45 s → 0.13 s). Cost: pinned host RAM, verification of hybrid support.
3. If an end-of-project experiment budget exists, a quick *read-only* check of how concentrated attention is on our
   books (fraction of mass in top-10% tokens at a few layers) would tell us how far from "safe" approximation we are;
   purely informational, not for submission.

## Rule / risk check
- Partial-KV attention: accuracy risk against ≥95%/≥60% with no evidence on long summarization → reject.
- Skewing Q/K weights: counts as model/weight modification → reject.
- Host KV pool + prefetch: no rule issue (explicit copies, no UVM), bit-exact → OK; functional risk only.
