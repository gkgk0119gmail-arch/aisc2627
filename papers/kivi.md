# KIVI — arXiv 2402.02750 (Liu, Yuan, Jin, Zhong, Xu, Braverman, Chen, Hu; Rice / TAMU / Stevens / CMU, ICML '24)

"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"

## Problem
KV cache dominates memory and bandwidth at large batch / long context; INT4 per-token round-to-nearest is fine but INT2
collapses. KIVI asks how to get to 2-bit KV without finetuning.

## Key idea / mechanism
- **Asymmetric layout from element statistics**: keys have a few fixed outlier *channels* (same as activation outliers),
  so quantize K **per-channel** (group along tokens within a channel) to confine error to those channels. Values have
  no outlier pattern, but the attention output is a sparse weighted sum of value rows, so quantize V **per-token** so a
  token's error does not leak into other tokens. Fake-quant on Llama-2-13B: 2-bit K-per-token/V-per-token → CoQA 52.9;
  K-per-channel/V-per-token → 63.5 (16-bit: 66.4); any per-channel V → ~3.
- **Streaming data structure**: per-channel K quantization needs a group of tokens, so K is split into a *grouped*
  part (quantized in groups of G=32 tokens) and a *residual* part of up to R=128 most-recent tokens kept in full
  precision; once R tokens accumulate they are quantized in one shot. V likewise keeps the last R tokens in full
  precision (FIFO queue) and quantizes per-token on pop. Attention logits = concat(tQ·Q(K_g)ᵀ, tQ·K_rᵀ).
- Prefill passes exact K/V to the next layer and only the stored cache is quantized. Fused dequant-matmul CUDA kernel
  (Q_MatMul), Triton quantization kernel; zero-point and scale per group (fp16) — effective ~2.5–3 bits/elem at G=32.
- The full-precision residual window is what makes hard generation (GSM8K) survive: fake 2-bit with no window drops
  GSM8K 22.7 → 12.2 on Llama-2-13B; KIVI-2 gets 20.8. Group size 128 hurts (17.3); R in {32,96,128} is similar.

## Results claimed
- LM-Eval (CoQA, TruthfulQA, GSM8K), Llama-2-7B/13B, Mistral-7B: KIVI-2 within ~2 points of 16-bit; KIVI-4 ≈ lossless.
  Falcon-7B (MQA, single KV head) needs KIVI-4; KIVI-2 drops noticeably.
- **LongBench (≤4K/8K ctx, Table 4)** — the only summarization / ROUGE numbers:
  Llama2-7B MultiNews 3.51 → 1.14 (KIVI-2), QMSum 21.28 → 20.50; Llama2-7B-Chat MultiNews 26.36 → 25.48 (−3%),
  QMSum 20.54 → 20.46; Llama2-13B-Chat QMSum 20.37 → 20.76, MultiNews 25.69 → 25.25; Mistral-7B MultiNews 19.99 →
  17.92 (−10%), Qasper 8.12 → 6.92 (−15%). Averages across 8 tasks move ≤0.7 points; KIVI-4 is within ~0.3 everywhere.
- Needle-in-a-haystack at 27–30K tokens (Llama-3-8B-Instruct, Mistral-7B-v0.2): KIVI-2 and KIVI-4 preserve retrieval.
- Efficiency (Llama-2-7B, A100-80GB, ShareGPT 161 in / 338 out): 2.6× lower peak memory, up to 4× batch, 2.35–3.47×
  throughput. No measurements at ≥100K context; quantization overhead during prefill is noted as future work.

## Applicability to AISC
- **Where we stand**: FP8 KV (E4M3, 16 KiB/token for the 8 attention layers) is in use and measured accuracy-safe on
  our workload (mean ratio 0.993 vs BF16, 0 requests below 60%). GPU KV 5.5 GiB = 349k tok ≈ 2 books.
- **Memory arithmetic if we went to KIVI-2**: ~2 bits + per-32 scales/zeros ≈ 3 bits/elem → ~6 KiB/token (+128 residual
  tokens/seq in BF16, negligible). 5.5 GiB would hold ~900k tokens ≈ 5–7 books instead of 2; KIVI-4 → ~10 KiB/token,
  ~3.5 books. But GPU capacity is not what limits us on the sample: with a book every ~55 s and 6 requests inside ~1
  minute, 2–3 live books are typical and we already sit at the 5/6 prefix-hit ceiling. Extra capacity for inactive books
  is what host offload provides losslessly (512 GiB ≈ 150 books FP8).
- **Bandwidth side-benefit (quantified)**: at decode each sequence reads its full KV per step; a 200k book is 3.2 GiB
  FP8 → ~2 ms at ~1.5 TB/s; six concurrent requests on the same book ≈ 19 GiB/step ≈ 13 ms, comparable to the ~12 ms
  weight read. KIVI-2 would cut that to ~5 GiB (~9 ms/step saved → maybe −25–30% TPOT under full load). TPOT is not
  the scoring bottleneck (QPS ceiling is set by arrivals; SLO is 10× single-run), so this is a nice-to-have.
- **Accuracy risk vs ≥95% mean / ≥60% per request**: KIVI's own ROUGE results show per-task drops of 3–15% on 7B models
  at ≤8K context (Mistral MultiNews −10%, Qasper −15%, Llama2-7B MultiNews −67% in absolute terms on a tiny score).
  Our summaries are 100k–200k tokens on a different architecture (Qwen3.5 GQA, 4 KV heads, head_dim 256; outlier
  channel structure unverified), scored per request, and FP8 already puts the weakest request at 68–75% of BF16.
  Going to 2-bit is very likely to push individual summary requests under 60% → **not worth it**. KIVI-4 is close to
  lossless in the paper and might be safe, but gains only 1.6× over FP8 and needs the same kernel work.
- **Engineering**: not in vLLM v0.34.0 (only fp8 e4m3/e5m2 KV dtypes). Would require a custom paged-attention kernel
  with per-channel K groups + residual window inside the FlashInfer/hybrid path, with 1088-token FP8-aligned blocks.
  Weeks of work with high bug risk, for no sample-workload gain.
- **Mamba/GDN state not covered**: the 24 GDN layers' recurrent state (~48 MiB/seq fp32, ~0.75 GiB at 16 seqs) is
  untouched by any KV quantization paper; quantizing recurrent state compounds error over 200k steps and is riskier
  than attention KV. Not a candidate.

## Concrete action items
1. Keep FP8 KV; do not pursue 2-bit (or 4-bit) KV quantization for the submission. Spend the effort on lossless
   capacity (host offload) instead.
2. Record KIVI's per-channel-K / per-token-V finding in DESIGN.md as the reason that, *if* FP8 ever shows a problem on
   the A100 (sm80 FP8 KV untested locally), the next fallback is BF16 KV + offload, not a lower-bit format.
3. Optional diagnostic only: dump K/V magnitude stats for one book on our model to see whether Qwen3.5 has the same
   key-channel outliers; useful for understanding FP8 behaviour, not for changing the format.

## Rule / risk check
- KV quantization is not weight quantization, so it is not banned (FP8 KV is already in the candidate), but the
  ≥60% per-request floor is the binding constraint and KIVI-2's own summarization numbers show drops that would break it.
- No evidence at 100k–200k tokens, no vLLM implementation, hybrid-model kernel risk → reject for this competition.
