#!/usr/bin/env bash
set -euo pipefail
# Submission defaults (see EXPERIMENTS.md "cand3"/"cand4" and DESIGN.md):
#  - language model only (no vision tower); max-model-len 262144 = the model's full context (11 of the 103
#    dataset books are 212k–262k tokens; a shorter limit would answer them with HTTP 400 = an eval error)
#  - FP8 KV cache with a fixed pool (5.5 GiB ≈ 349k tokens; 5.0 GiB when the MTP head is loaded)
#  - input embedding table kept in pinned host memory (aisc_patches AISC_EMBED_UVA), weights stay BF16
#  - prefill chunk 2176 = 2 × the hybrid Mamba block (1088 tokens with FP8); sub-block chunks are slow
#  - host KV offload (64 GiB, or up to KV_OFFLOAD_TARGET_GIB of the 512 GiB container RAM) + cache-aware admission: siblings of a resident book
#    are admitted first and evicted books are reloaded from host instead of re-prefilled
#  - decode protection: prefill only every 2nd engine step (AISC_FORCE_PSI keeps it active under backlog)
#  - MTP speculative decoding with the checkpoint's own MTP head (AISC_MTP=1, allowed by the organizers)
#  - gated urgency admission (AISC_SJF=1, plugin): arrival order normally; when >= AISC_SJF_BOOKS different cold
#    books are waiting, the cold books are admitted most-urgent (wait / cold tokens) first
# Any arguments passed to the container replace DEFAULT_ARGS (used for local experiments).
export AISC_EMBED_UVA=${AISC_EMBED_UVA:-1}
export AISC_FORCE_PSI=${AISC_FORCE_PSI:-1}
AISC_MTP=${AISC_MTP:-1}
export AISC_SJF=${AISC_SJF:-0} AISC_SJF_BOOKS=${AISC_SJF_BOOKS:-3}
# cand6 compute patches (plugin; each is exact for the main model's outputs, see aisc_patches/*.py):
#  AISC_ATTN_BF16  long-context prefill attention: dequantize the FP8 KV once per layer/chunk, BF16 kernel, exact merge
#  AISC_DCE        skip attention kernels whose output nothing observes (MTP head on non-final prompt chunks; last
#                  layer on chunks ending > AISC_DCE_L31 tokens before the prompt end -> only MTP drafts can change)
#  AISC_TOK_REUSE  API server: reuse the tokenization of a sibling prompt's shared prefix (exact, cut at a
#                  pre-tokenizer boundary)
export AISC_ATTN_BF16=${AISC_ATTN_BF16:-0} AISC_DCE=${AISC_DCE:-0} AISC_DCE_L31=${AISC_DCE_L31:-4096} AISC_TOK_REUSE=${AISC_TOK_REUSE:-0}
# cand8 (each off unless the image default or the environment turns it on):
#  AISC_EDF           inside the AISC_SJF gate, admit cold books earliest-deadline first (deadline = arrival +
#                     S x solo time of that prompt, solo time self-calibrated) instead of most-stretched first
#  AISC_DCE_MTP_TAIL  skip the MTP head's MLP and norms on prompt chunks that produce no draft (exact, needs AISC_DCE)
#  AISC_PMU=N         prefix-cache match unit of N tokens with a shared-prefix state checkpoint (vLLM options):
#                     a sibling request reuses the book up to the last N-token boundary instead of the last block
export AISC_EDF=${AISC_EDF:-0} AISC_DCE_MTP_TAIL=${AISC_DCE_MTP_TAIL:-0}
AISC_PMU=${AISC_PMU:-0}
# cand9 (off unless the image default or the environment turns it on):
#  AISC_FINE_HITS=1   needs AISC_PMU: register the interior match-unit boundaries of the prompt's last blocks, so the
#                     first sibling of a book detects the shared-prefix junction and caches the state there; later
#                     siblings then compute only their question instead of everything since the last full block
#  AISC_EDF_CAP=sec   needs AISC_EDF: a cold book's deadline is at most "first token within <sec> of arrival" (keeps
#                     the longest books ahead of the client's 3600 s timeout under sustained overload); 0 = no cap
export AISC_FINE_HITS=${AISC_FINE_HITS:-0} AISC_EDF_CAP=${AISC_EDF_CAP:-0}
# cand10 (off unless the image default or the environment turns it on):
#  AISC_DETOK_SUFFIX=1  prime each request's streaming detokenizer with the last >= 16 cleanly decoding prompt tokens
#                       instead of the whole prompt (vLLM decodes the whole prefill twice at the first output token:
#                       ~55 ms of the API server per 120k-token request); emitted text is identical
export AISC_DETOK_SUFFIX=${AISC_DETOK_SUFFIX:-0}
#  AISC_PRE_CKPT=1  keep the recurrent state one cache block below the last block boundary of a cold prompt, so a
#                   sibling whose shared text ends before that boundary resumes there instead of at token 0
export AISC_PRE_CKPT=${AISC_PRE_CKPT:-0}
# HTTP keep-alive: uvicorn closes an idle connection after 5 s by default. A client that reuses a pooled connection
# at that very moment (the official aiohttp client does, ~2 ms window) gets "Server disconnected" = a failed request
# (seen once in ~2400 local requests, reproduced with scripts/lab/keepalive_race.py: 44 / 640 at 5.000 s +- 15 ms,
# 0 / 640 with this setting). Let the client be the side that closes idle connections.
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-3600}
# GPU KV pool size. Up to v0.10.x a fixed 5.0 GiB (--kv-cache-memory-bytes, sized on the local 3090 with ~0.7 GiB
# to spare). On the evaluation server that did not fit: v0.10.0 failed at startup with "GPU memory exhausted while
# allocating the KV cache" (organizers' mail of 2026-12-11). Now vLLM sizes the pool itself from what is free at
# startup (gpu_memory_utilization below, after its own profile of weights, activations and CUDA graphs on the real
# card), and max-model-len -1 lets it shorten the context instead of refusing to start if the pool is smaller than
# one 262144-token request. KV_CACHE_BYTES=<bytes> restores a fixed pool.
KV_ARGS=()
if [[ -n "${KV_CACHE_BYTES:-}" ]]; then KV_ARGS=(--kv-cache-memory-bytes "$KV_CACHE_BYTES"); fi
# Host KV store size (GiB). The store is an mmap in /dev/shm that vLLM pre-faults and pins at start; one 1088-token
# block is 20.05 MB, so 64 GiB holds about 25 books and the 89 dataset books that fit the context need 200 GiB.
# KV_OFFLOAD_TARGET_GIB > 64 asks for a larger store where the container allows it: the size becomes
# min(target, free /dev/shm - 1, cgroup memory limit - 48, MemAvailable - 48), never below 64 (the size every
# earlier image used). KV_OFFLOAD_GIB set explicitly wins.
if [[ -z "${KV_OFFLOAD_GIB:-}" ]]; then
  KV_OFFLOAD_GIB=$(python3 - <<'PYEOF' || echo 64
import os, shutil
G = 2 ** 30
target = int(os.environ.get("KV_OFFLOAD_TARGET_GIB", "64"))
size = 64
if target > 64:
    caps = [target, shutil.disk_usage("/dev/shm").free / G - 1]
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
        except OSError:
            continue
        if v.isdigit() and int(v) < 2 ** 50:
            caps.append(int(v) / G - 48)
        break
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            caps.append(int(line.split()[1]) / 2 ** 20 - 48)
    size = max(64, int(min(caps)))
print(size)
PYEOF
)
fi
export KV_OFFLOAD_GIB
#  AISC_HOST_WARM=1  needs AISC_EDF: a waiting request whose book left the GPU cache but is in the host store is
#                    admitted right after the GPU-cached ones when its book fits into the free blocks, instead of
#                    being ordered like a cold book of that length
export AISC_HOST_WARM=${AISC_HOST_WARM:-0}
DEFAULT_ARGS=(
  --language-model-only
  --max-model-len "${MAX_MODEL_LEN:--1}"
  --max-num-batched-tokens 2176
  --max-cudagraph-capture-size 32
  --max-num-seqs 16
  --kv-cache-dtype fp8
  "${KV_ARGS[@]}"
  --kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_GIB"
  --cache-aware-admission-window 16 --cache-aware-admission-threshold 0.0
  --prefill-schedule-interval 2
)
if [[ $AISC_MTP == 1 ]]; then
  DEFAULT_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}')
fi
if [[ $AISC_PMU != 0 ]]; then
  DEFAULT_ARGS+=(--prefix-match-unit "$AISC_PMU" --enable-mamba-shared-prefix-checkpoint)
fi
if [[ $# -eq 0 ]]; then set -- "${DEFAULT_ARGS[@]}"; fi

# GPU budget: the evaluation caps GPU memory at 24GiB (weights included), regardless of the physical card size.
# Use min(free now, GPU_BUDGET_GIB = 23.5: the server process's own CUDA context comes on top) minus a reserve of
# 0.5 GiB, expressed as a fraction of total for vLLM. vLLM puts the KV pool into what is left of that after its
# profile and warm-up, and keeps its own allowance for transient activations inside it (0.87 GiB here).
# Local 3090 (22.65 GiB free at start): MTP off -> 300 blocks, 318k tokens, full 262144 context; with 1 GiB less
# free -> 224 blocks, max-model-len 236096 (the longest dataset request is 234692 + its answer).
GPU_UTIL=$(python3 -c "
import torch, os, sys
free, total = torch.cuda.mem_get_info()
budget = min(free, float(os.environ.get('GPU_BUDGET_GIB', '23.5')) * 2**30)
reserve = float(os.environ.get('GPU_RESERVE_GIB', '0.5')) * 2**30
print(f'[entrypoint] GPU free {free / 2**30:.2f} of {total / 2**30:.2f} GiB at start, budget {budget / 2**30:.2f} GiB', file=sys.stderr)
print(f'{(budget - reserve) / total:.4f}')")
echo "[entrypoint] gpu_memory_utilization=$GPU_UTIL AISC_EMBED_UVA=$AISC_EMBED_UVA AISC_FORCE_PSI=$AISC_FORCE_PSI AISC_MTP=$AISC_MTP AISC_SJF=$AISC_SJF/$AISC_SJF_BOOKS ATTN_BF16=$AISC_ATTN_BF16 DCE=$AISC_DCE/$AISC_DCE_L31 TOK_REUSE=$AISC_TOK_REUSE EDF=$AISC_EDF/cap$AISC_EDF_CAP MTP_TAIL=$AISC_DCE_MTP_TAIL PMU=$AISC_PMU FINE_HITS=$AISC_FINE_HITS DETOK_SUFFIX=$AISC_DETOK_SUFFIX PRE_CKPT=$AISC_PRE_CKPT HOST_KV=${KV_OFFLOAD_GIB}GiB HOST_WARM=$AISC_HOST_WARM args: $* ${VLLM_EXTRA_ARGS:-}"
# shellcheck disable=SC2086
exec vllm serve "${MODEL_PATH:-/model}" \
  --served-model-name "${SERVED_MODEL_NAME:-submission}" \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --gpu-memory-utilization "$GPU_UTIL" \
  "$@" ${VLLM_EXTRA_ARGS:-}
