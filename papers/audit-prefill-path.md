# Audit: exact inefficiencies in the prefill path (vLLM 0.34, Qwen3.5-9B hybrid)

Date: 2026-12-08. Read-only source audit of the image `aisc2627:cand7` (no GPU runs, nothing measured).
All `vllm/...` paths are relative to `/usr/local/lib/python3.12/dist-packages/` in the image.
Scope: one prefill chunk of 2176 new tokens, one request, on top of the shipped plugin
(`attn_seg.py`, `dce.py` level 1 + level 2 with `AISC_DCE_L31=4096`, pinned-host embedding table).

## Verdict

The main-model path is tight. I found no wasted GEMM, cast, copy or sync of any size inside the 32 layers.
What is left is dead work around the model, almost all of it in the MTP head:

| # | Finding | Exactness | Share of prefill time |
|---|---------|-----------|-----------------------|
| 1 | MTP head: `o_proj`, MLP and both norms run on all rows of non-final chunks, output discarded | bit-identical | about 1.0-1.6 % |
| 2 | LM head (1 x 248320 GEMM, 2 GB weight read) + sampler on non-final chunks, result discarded | bit-identical | about 0.2-0.4 %, pure-prefill steps only |
| 3 | Layer 31 `o_proj` multiplies an all-zero input when DCE level 2 fires | value-identical (sign of zero at most) | about 0.1-0.15 % |
| 4 | MTP embedding lookup repeats the main model's lookup shifted by one row, over PCIe | bit-identical | about 0.1-0.3 %, unmeasured |
| 5 | q and gate columns of `qkv_proj` are dead where the attention kernel is skipped (MTP; layer 31) | reassociation only | about 0.2-0.3 % each |
| 6 | Final chunk: MTP attention, `o_proj`, MLP needed for the last row only | reassociation only, first draft token | about 5-8 % of that one step |
| 7 | FLA Triton kernels autotuned at T=64, used at T=2176 | reassociation only | below 0.5 % |

Bit-identical items add up to roughly 1.5-2.5 % of prefill GPU time. There is no 5 % item.
The remaining cost is the live GEMMs themselves (cuBLAS), which this audit cannot make cheaper exactly.

How the shares were estimated: GEMM cost in "units" = output columns per 4096-wide input row
(FLOPs/row = units x 4096 x 2). Share of all GEMM FLOPs, then multiplied by the GEMM share of prefill
wall time, 0.4-0.7 (EXPERIMENTS.md 2026-12-06 profile: GEMM 69 % early context, 39 % late context,
measured with stock attention; with `attn_seg` the late-context value is higher). Memory-bound items
(2, 4) are estimated from bytes moved against a chunk time of 0.5-1.5 s (3090: 1.3-1.9k tok/s).

| Block | Units | Count | Share of GEMM FLOPs |
|-------|-------|-------|---------------------|
| MLP (`gate_up` 24576 + `down` 12288) | 36864 | 32 | 67.5 % |
| GDN projections (`in_proj_qkvz` 12288 + `in_proj_ba` 64 + `out_proj` 4096) | 16448 | 24 | 22.6 % |
| Attention projections (`qkv_proj` 10240 = q 4096 + gate 4096 + k 1024 + v 1024; `o_proj` 4096) | 14336 | 8 | 6.6 % |
| MTP head (`fc` 8192 + attention 14336 + MLP 36864) | 59392 | 1 | 3.4 % |
| Total | 1,748,480 (about 14.3 GFLOP per token) | | |

## Trace of one chunk (2176 rows, BF16 unless noted)

| Stage | Work | Kernel | Rows | Live? |
|-------|------|--------|------|-------|
| Embedding | gather 17.8 MB from pinned host table | UVA gather | 2176 | yes |
| GDN layer x24: input norm | fused add + RMSNorm in place | FlashInfer `gemma_fused_add_rmsnorm` | 2176 | yes |
| `in_proj_qkvz`, `in_proj_ba` | 4096 -> 12288, 4096 -> 64 | cuBLAS (`F.linear`) | 2176 | yes, all columns used |
| causal conv1d | [2176, 8192], kernel 4 | Triton | 2176 | yes |
| post-conv prep | split + l2norm + gating; g/beta fp32 | one Triton kernel | 2176 | yes |
| delta rule | cumsum, KK^T (fp32), solve_tril, w/u, h (fp32 state), o; 34 chunks of 64 | 6 FLA Triton kernels | 2176 | yes |
| state gather/scatter | fp32 [32,128,128] = 2 MB | index ops | 1 seq | yes |
| gated RMSNorm + `out_proj` | in place; 4096 -> 4096 | Triton; cuBLAS | 2176 | yes |
| Attention layer x8: `qkv_proj` | 4096 -> 10240 | cuBLAS | 2176 | yes (see 5 for layer 31) |
| q/k RMSNorm + RoPE + gate split | fused | Triton | 2176 | yes |
| KV write | FP8 conversion, 4.5 MB per layer | `reshape_and_cache_flash` (C++) | 2176 | yes |
| attention kernel | whole context | `attn_seg` / FlashInfer | 2176 | already handled by plugin |
| sigmoid gate mul + `o_proj` | 4096 -> 4096 | Triton; cuBLAS | 2176 | dead in layer 31 under level 2 (3) |
| MLP x32: post norm, `gate_up`, SiLU-mul, `down` | 4096 -> 24576 -> 12288 -> 4096 | FlashInfer; cuBLAS; `_C.silu_and_mul`; cuBLAS | 2176 | yes |
| Final norm | RMSNorm | FlashInfer | 2176 | yes (MTP input for every row) |
| LM head + sampler | 1 x 248320 GEMM, Gumbel/top-k kernels | cuBLAS, Triton | 1 | dead on non-final chunks (2) |
| MTP: embedding | second gather of 17.8 MB | UVA gather | 2176 | redundant (4) |
| MTP: `fused_pre_fc_norms`, `fc` | 8192 -> 4096 | Triton; cuBLAS | 2176 | yes (feeds MTP K/V) |
| MTP: input norm, `qkv_proj`, K/V write | | as above | 2176 | k, v live; q, gate dead (5) |
| MTP: attention kernel | | | 2176 | skipped by DCE level 1 |
| MTP: gate mul, `o_proj`, post norm, MLP, final norm | 40960 units | cuBLAS etc. | 2176 | dead on non-final chunks (1) |

## Findings

### 1. MTP head tail is dead on non-final prefill chunks (bit-identical, about 1.0-1.6 %)

Evidence:
- `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:339-389`: `_prefill` runs the whole
  drafter on all rows, then at 370 `if skip_sample: return` with the comment "No drafts are needed; this
  pass only keeps the drafter KV in sync". Otherwise it reads `last_hidden_states[last_token_indices]`,
  one row per request (385-387).
- `vllm/models/qwen3_5/nvidia/mtp.py:123-179`: `fc` -> one `Qwen3_5DecoderLayer` -> `self.norm`, all rows.
- `vllm/models/qwen3_5/nvidia/model.py:399-464`: the layer always runs post-attention norm and MLP.
- `vllm/v1/core/sched/scheduler.py:3005-3008`: drafts of `is_prefill_chunk` requests are dropped, so in
  mixed decode + prefill steps the prefill rows' MTP output is unobserved too.

The MTP layer's K/V depend only on its input. With the attention kernel already skipped (DCE level 1),
everything after the K/V write is dead for rows of a request that is still prefilling after this step:
sigmoid-gate mul, `o_proj` (4096), post-attention norm, MLP (36864), final norm.
40960 / 1,748,480 = 2.34 % of GEMM FLOPs, times 0.4-0.7 = 0.9-1.6 % of prefill time, plus the SiLU and
norm kernels (below 0.1 %).

Exactness: bit-identical for prefill-only steps (nothing computed is read). In mixed steps the decode
rows' drafts would come from a GEMM with fewer rows; cuBLAS may pick another kernel, so those drafts are
reassociation-level at worst. Drafts only; verified tokens cannot change.

Patch sketch: same shape as `latefill.layer_forward` (`aisc_patches/latefill.py:82-113`), restricted to
the MTP layer.
- Wrap `TargetDependentARSpeculator.propose` to compute the dead rows on CPU from `input_batch`:
  request i is dead when `num_computed_prefill_tokens_np[i] + scheduled_i < prefill_len_np[i]`
  (`vllm/v1/worker/gpu/input_batch.py:70-87`), or reuse `dce.REMAINING`. Check the field semantics in lab mode.
- Wrap `Qwen3_5MultiTokenPredictor.forward` to set a flag around the layer call. In the layer: run
  `input_layernorm.forward_fused`, `self_attn.qkv_proj`, `_project_qkv_gate`, `self_attn.attn(q, k, v)`
  (writes K/V), then run gate mul, `o_proj`, post norm and MLP on the live rows only (decode rows come first).
- Skip `self.norm` for dead rows. If no row is live, return any buffer of the right shape.
- Bypass when `torch.cuda.is_current_stream_capturing()`.

### 2. LM head and sampler run for non-final chunks (bit-identical, about 0.2-0.4 %)

Evidence:
- `vllm/v1/worker/gpu/model_runner.py:1703-1731`: `sample` always computes
  `compute_sample_logits(hidden_states[input_batch.logits_indices])`, one row per request, every step.
- `vllm/v1/worker/gpu/input_batch.py:545-562`: `get_num_sampled_and_rejected` then sets the sample count
  to 0 for requests that are not done prefilling, so the token is discarded.

Cost is memory-bound, not FLOP-bound: a 1-row GEMM reads the 248320 x 4096 BF16 weight (2.03 GB), about
2-3 ms, plus about 1 ms of sampler kernels, against 0.5-1.5 s per chunk. It saves nothing in mixed steps,
where decode rows need the weight read anyway.

Exactness: the Gumbel noise is a stateless hash of (seed, position)
(`vllm/v1/worker/gpu/sample/gumbel.py:105-121`), so skipping a draw does not shift any other request's stream.

Patch sketch: wrap `ModelState.compute_sample_logits` (`vllm/v1/worker/gpu/model_states/interface.py:256`).
When every request in the batch is still prefilling after this step, return a cached zero tensor of shape
`[num_reqs, vocab]`. The sampler still runs on it (about 1 ms); skipping the sampler too needs a wrapper
around `sample` that fabricates a `SamplerOutput`, which is more fragile.

### 3. Layer 31 `o_proj` on zeros under DCE level 2 (value-identical, about 0.1-0.15 %)

Evidence: `vllm/model_executor/models/qwen3_next.py:470-494`. `Dce.run` returns zeros
(`aisc_patches/dce.py:116-123`), then `fused_sigmoid_gate_mul(0, gate)` and `o_proj` (no bias) still run
on 2176 rows. 4096 / 1,748,480 = 0.23 % of GEMM FLOPs.

Exactness: the result is exactly zero either way. A GEMM of zeros can produce -0.0 where returning +0.0
would not; that can only flip the sign of an exact zero in the residual. Value-identical.

Patch sketch: in the wrapped attention forward, when the DCE proxy reports the kernel was skipped for
this layer, return a zero tensor instead of calling the gate mul and `o_proj`.

Not exact, so not proposed: skipping layer 31's MLP. It feeds the MTP K/V and would be a new approximation.

### 4. MTP embedding lookup duplicates the main model's (bit-identical, about 0.1-0.3 %, unmeasured)

Evidence: `vllm/models/qwen3_5/nvidia/mtp.py:135-136` calls `embed_input_ids` again; the speculator builds
its ids with `prepare_prefill_inputs` (`speculator.py:164-174`), the main ids shifted by one within each
request. The table is shared (`vllm/v1/worker/gpu/spec_decode/eagle/utils.py:83-112`,
`mtp_use_dedicated_embeddings: false`) and sits in pinned host memory, so this is a second 17.8 MB gather
over PCIe, roughly 1-2 ms per chunk.

Patch sketch: clone the main `inputs_embeds` at the top of `Qwen3_5Model.forward` (the first layer
overwrites it in place), pass `clone[1:]` shifted to the MTP forward as `inputs_embeds`, and gather only
the last row of each request. Assert equality against the stock lookup in lab mode before shipping; I did
not read the `prepare_prefill_inputs` kernel body.

### 5. Dead q and gate columns of `qkv_proj` (reassociation only, about 0.2-0.3 % each)

Where the attention kernel is skipped (MTP on non-final chunks; layer 31 under level 2), q and gate
(8192 of 10240 columns, 0.47 % of GEMM FLOPs per layer) are never read. Slicing the weight to the k/v
rows changes the GEMM shape, so cuBLAS may choose another kernel and the K/V could differ in the last bit.
For the MTP layer that touches drafts only. For layer 31 it touches main-model K/V, which I would not ship
without a bitwise check on the A100. The fused q/k norm + RoPE kernel would also need a k-only call.

### 6. Final chunk: MTP work for the last row only (reassociation only, first draft token)

On the last chunk of a prompt DCE level 1 does not fire (`dce.py:139-141`, `left <= 0`), so the MTP
attention kernel runs 2176 queries over the whole context and `o_proj` + MLP run on all rows, while only
the last row is read (`speculator.py:385-387`). That is 1 of 9 attention kernels plus 2.3 % of the GEMMs
for one step per request: negligible for cold prompts (1 of 30-120 chunks), about 5-8 % of the single
prefill step of a cache-hit sibling, which is tens of milliseconds of TTFT. A one-row attention call and a
one-row GEMM are not guaranteed bit-equal to the batched ones, so the first draft token may differ.

### 7. Minor (each below 0.5 %)

- FLA kernels are autotuned once with T = 64 (`qwen_gdn_linear_attn.py:1517-1657`) and the chosen config
  is reused for T = 2176 because the autotune key omits T. The choice is timing-noise dependent, and block
  sizes change summation order, so last-bit GDN results can differ between server starts. Pinning the
  configs would fix reproducibility; speed gain is bounded by the GDN kernels' 1-2 % share.
- `core_attn_out[:n] = core_attn_out_non_spec.squeeze(0)` (`qwen_gdn_linear_attn.py:2114-2115`): an extra
  17.8 MB copy per GDN layer because `chunk_gated_delta_rule` is not given the output buffer (2055-2071).
- `self.hidden_states[:n].copy_(hidden_states)` (`speculator.py:184`): 17.8 MB per chunk.
- Stock FlashInfer `plan()` still runs when a plugin proxy replaces `run`
  (`vllm/v1/attention/backends/flashinfer.py:1902`): CPU only.

## Inspected and found efficient

- Logits: one row per request, never the whole chunk. Prompt-logprob path returns immediately
  (`sample/prompt_logprob.py:136-140`).
- MLP: `gate_up` is one merged GEMM, SiLU-mul is one C++ kernel, inputs are contiguous, no dtype casts.
  The 160 MB of SiLU traffic per layer is necessary and cannot be fused without replacing cuBLAS.
- Norms: fused add + RMSNorm in place; no separate residual add.
- GDN: prep fused into one Triton kernel; conv output is contiguous (`empty_like` keeps the channel-last
  layout); fp32 only for g, beta, state and the KK^T matrix; chunk indices are precomputed on CPU
  (`v1/attention/backends/gdn_attn.py:287-327`); no per-token Python loop.
- Syncs: no `.cpu()` or `.item()` on GPU tensors inside the forward. One `seq_lens.cpu()` per step in the
  FlashInfer builder (`flashinfer.py:1706`).
- KV write: 4.5 MB per layer. Mamba state pre-copy: one fused kernel that exits unless a block boundary is
  crossed (`model_states/mamba_hybrid.py`).
- Host KV offload: copies run on separate low-priority CUDA streams with event polling
  (`v1/simple_kv_offload/worker.py:178-181, 345-379`); no blocking sync in normal steps.

## Not located or not verified

- Nothing was measured. All shares come from FLOP counts, byte counts and the 3090 profile; A100 timings
  are unknown.
- cuBLAS kernel selection as a function of row count and width. Every "reassociation only" label and the
  mixed-step caveat in finding 1 rest on that; a bitwise comparison on the A100 is required.
- Whether M = 2176 is a good GEMM shape for cuBLAS. I believe the profiled 256x128 tile divides it evenly,
  by reasoning only. A microbenchmark of `F.linear` at M = 2048 / 2176 / 2304 would settle it.
- Kernel bodies of `chunk_o`, `wy_fast`, `chunk_scaled_dot_kkt`, `solve_tril`, `fused_pre_fc_norms` and
  `models/qwen3_5/nvidia/ops/*`: only pipeline, grids, dtypes and autotune lists were read.
- `v1/worker/gpu/block_table.py`, scheduler and KV-manager CPU cost per step at 200k-token contexts: not read.
- `model_executor/layers/mamba/checkpoint.py`: not read; state size bounds it at about 50 MB per block boundary.
- CUDA-graph dispatch for 2176-token batches: taken from `--max-cudagraph-capture-size 32`, not traced
  through `cudagraph_utils.py`.
- Whether offload D2H copies compete with the forward for memory bandwidth.
