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
AISC_MTP=${AISC_MTP:-1}  # 1, 0 or auto (see "MTP auto" below)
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
# cand14 (off unless the image default or the environment turns it on):
#  AISC_TPOT_GUARD=1  hold prefill on a step when a decoding request's mean TPOT has no room for a mixed step
#                     (budget AISC_TPOT_K x the measured decode step); short answers then decode without prefill
#                     chunks in between (see aisc_patches/tpotguard.py)
export AISC_TPOT_GUARD=${AISC_TPOT_GUARD:-0}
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
)
# prefill only every PSI-th engine step (default arguments only): 2 with MTP (validated since v0.4.0); without MTP
# a decode step is half as productive, so short answers that land on prefill steps exceed their TPOT budget
# (cand13 locally: TPOT max 357 ms at PSI 2, 299 ms at PSI 3 with equal throughput) -> 3
PSI_MTP=${AISC_PSI_MTP:-2}
PSI_NOMTP=${AISC_PSI_NOMTP:-3}
MTP_ARGS=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}')
if [[ $AISC_MTP == 1 ]]; then
  DEFAULT_ARGS+=("${MTP_ARGS[@]}")
fi
if [[ $AISC_PMU != 0 ]]; then
  DEFAULT_ARGS+=(--prefix-match-unit "$AISC_PMU" --enable-mamba-shared-prefix-checkpoint)
fi
# AISC_MTP=auto (only with the default arguments): the MTP head costs ~0.5 GiB of non-KV GPU memory plus larger
# KV blocks, so with MTP the pool holds fewer tokens. Try MTP when the usable budget is >= AISC_MTP_TRY_GIB; vLLM
# then reports the context it can serve ("Maximum concurrency for N tokens per request", logged during engine init,
# before the API port opens). If N < AISC_MIN_MODEL_LEN (262144, the full context: v0.12.0 kept MTP with a
# shorter context on the evaluation card and about 8 % of the requests - the longest books, up to 255371 tokens
# in the local 86 books, not 234692 as assumed before - were refused and scored 0)
# or the MTP engine fails to start, stop it and start without MTP. Local 3090: usable ~22.2 GiB -> MTP not tried;
# MTP there would give N = 220864.
MTP_AUTO=0
if [[ $AISC_MTP == auto && $# -eq 0 ]]; then MTP_AUTO=1; fi
USE_DEFAULT=0
if [[ $# -eq 0 ]]; then set -- "${DEFAULT_ARGS[@]}"; USE_DEFAULT=1; fi

# GPU budget: the evaluation caps GPU memory at 24GiB (weights included), regardless of the physical card size.
# Use min(free now, GPU_BUDGET_GIB = 23.2 (23.5 up to v0.11.0; a shuffled 86-book run spiked 0.5 GiB above the usable budget, so keep 0.8 GiB under the 24 GiB cap): the server process's own CUDA context comes on top) minus a reserve of
# 0.5 GiB, expressed as a fraction of total for vLLM. vLLM puts the KV pool into what is left of that after its
# profile and warm-up, and keeps its own allowance for transient activations inside it (0.87 GiB here).
# Local 3090 (22.65 GiB free at start): MTP off -> 300 blocks, 318k tokens, full 262144 context; with 1 GiB less
# free -> 224 blocks, max-model-len 236096 (the longest dataset request is 234692 + its answer).
gpu_util() {
  python3 -c "
import torch, os, sys
free, total = torch.cuda.mem_get_info()
budget = min(free, float(os.environ.get('GPU_BUDGET_GIB', '23.2')) * 2**30)
reserve = float(os.environ.get('GPU_RESERVE_GIB', '0.5')) * 2**30
print(f'[entrypoint] GPU free {free / 2**30:.2f} of {total / 2**30:.2f} GiB at start, budget {budget / 2**30:.2f} GiB', file=sys.stderr)
print(f'{(budget - reserve) / total:.4f} {(budget - reserve) / 2**30:.3f}')"
}
read -r GPU_UTIL USABLE_GIB < <(gpu_util)
serve() {
  vllm serve "${MODEL_PATH:-/model}" \
    --served-model-name "${SERVED_MODEL_NAME:-submission}" \
    --host 0.0.0.0 --port "${PORT:-8000}" \
    --gpu-memory-utilization "$GPU_UTIL" \
    "$@" ${VLLM_EXTRA_ARGS:-}
}
if [[ $MTP_AUTO == 1 ]]; then
  MIN_LEN=${AISC_MIN_MODEL_LEN:-262144}
  if python3 -c "import sys; sys.exit(0 if $USABLE_GIB >= float('${AISC_MTP_TRY_GIB:-22.4}') else 1)"; then
    echo "[entrypoint] MTP auto: usable ${USABLE_GIB} GiB >= ${AISC_MTP_TRY_GIB:-22.4}, trying MTP (needs max-model-len >= $MIN_LEN)"
    TRY_LOG=$(mktemp /tmp/aisc_mtp_try.XXXXXX)
    # own session, so the engine core process can be stopped together with the API server
    setsid bash -c "$(declare -f serve); $(declare -p GPU_UTIL); serve \"\$@\"" _ "$@" "${MTP_ARGS[@]}" --prefill-schedule-interval "$PSI_MTP" > >(tee -a "$TRY_LOG") 2>&1 &
    TRY_PID=$!
    trap 'kill -TERM -- -$TRY_PID 2>/dev/null; wait $TRY_PID; exit 143' TERM INT
    verdict=""
    while [[ -z $verdict ]]; do
      if ! kill -0 "$TRY_PID" 2>/dev/null; then verdict=died; break; fi
      n=$(grep -oE 'Maximum concurrency for [0-9,]+ tokens per request' "$TRY_LOG" | head -1 | grep -oE '[0-9,]+' | tr -d ,) || true
      if [[ -n $n ]]; then
        if (( n >= MIN_LEN )); then verdict=ok; else verdict="short ($n)"; fi
      fi
      sleep 0.5
    done
    if [[ $verdict == ok ]]; then
      echo "[entrypoint] MTP auto: MTP on, max-model-len $n"
      set +e; wait "$TRY_PID"; rc=$?; set -e
      exit $rc
    fi
    echo "[entrypoint] MTP auto: MTP engine $verdict, restarting without MTP"
    kill -TERM -- -"$TRY_PID" 2>/dev/null || true
    for _ in $(seq 120); do kill -0 "$TRY_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- -"$TRY_PID" 2>/dev/null || true
    wait "$TRY_PID" 2>/dev/null || true
    trap - TERM INT
    # wait until the processes of the trial are gone and their GPU memory is back
    for _ in $(seq 60); do pgrep -f "vllm serve" >/dev/null || break; sleep 0.5; done
    python3 -c "
import time, torch
want = $USABLE_GIB * 2**30
for _ in range(120):
    free, _t = torch.cuda.mem_get_info()
    if free >= want: break
    time.sleep(0.5)" || true
    rm -f /dev/shm/vllm_offload_*.mmap 2>/dev/null || true
    read -r GPU_UTIL USABLE_GIB < <(gpu_util)
  else
    echo "[entrypoint] MTP auto: usable ${USABLE_GIB} GiB < ${AISC_MTP_TRY_GIB:-22.4}, MTP off"
  fi
  AISC_MTP=0
fi
if [[ $USE_DEFAULT == 1 ]]; then
  if [[ $AISC_MTP == 1 ]]; then set -- "$@" --prefill-schedule-interval "$PSI_MTP"
  else set -- "$@" --prefill-schedule-interval "$PSI_NOMTP"; fi
fi
echo "[entrypoint] gpu_memory_utilization=$GPU_UTIL AISC_EMBED_UVA=$AISC_EMBED_UVA AISC_FORCE_PSI=$AISC_FORCE_PSI AISC_MTP=$AISC_MTP AISC_SJF=$AISC_SJF/$AISC_SJF_BOOKS ATTN_BF16=$AISC_ATTN_BF16 DCE=$AISC_DCE/$AISC_DCE_L31 TOK_REUSE=$AISC_TOK_REUSE EDF=$AISC_EDF/cap$AISC_EDF_CAP MTP_TAIL=$AISC_DCE_MTP_TAIL PMU=$AISC_PMU FINE_HITS=$AISC_FINE_HITS DETOK_SUFFIX=$AISC_DETOK_SUFFIX PRE_CKPT=$AISC_PRE_CKPT HOST_KV=${KV_OFFLOAD_GIB}GiB HOST_WARM=$AISC_HOST_WARM TPOT_GUARD=$AISC_TPOT_GUARD args: $* ${VLLM_EXTRA_ARGS:-}"
# shellcheck disable=SC2086
exec vllm serve "${MODEL_PATH:-/model}" \
  --served-model-name "${SERVED_MODEL_NAME:-submission}" \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --gpu-memory-utilization "$GPU_UTIL" \
  "$@" ${VLLM_EXTRA_ARGS:-}
