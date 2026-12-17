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
# cand40: repetition guard (aisc_patches/loopguard.py; a token that would repeat a 32-token passage of the request's
# own output is excluded, same rule for every request - allowed by the organizers' answer of 2026-12-16). Passed
# through VLLM_EXTRA_ARGS because every start path of this script (MTP trial, fixed pool, default) appends it.
if [[ ${AISC_LOOPGUARD_ON:-0} == 1 && ${VLLM_EXTRA_ARGS:-} != *logits-processors* ]]; then
  export VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-} --logits-processors=aisc_patches.loopguard:LoopGuard"
fi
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
#  AISC_FIRST_CHUNK=K  send the first K generated tokens of a request as one SSE chunk (0/1 = every token separately).
#                      Allowed by the organizers (Q&A answer of 2026-12-12); see aisc_patches/firstchunk.py
export AISC_FIRST_CHUNK=${AISC_FIRST_CHUNK:-0}
#  AISC_COW_DIAG=phase  (image default since cand36) synchronize the device around every engine step that copies
#                        recurrent-state blocks and the step after it. Avoids the engine crash (illegal memory access,
#                        Xid 31) seen when a request resumes at a cached junction while another request prefills:
#                        deterministic after ~19 min of the shuffled 20-book run without it, none in 47 min with it
export AISC_COW_DIAG=${AISC_COW_DIAG:-0}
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
# AISC_MTP_K = draft length of the MTP head (1 = validated since v0.4.0; 2 - 3 give 2.1 - 2.4 accepted tokens per
# step against 1.74, measured 12-09)
MTP_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${AISC_MTP_K:-1}}")
if [[ $AISC_MTP == 1 ]]; then
  DEFAULT_ARGS+=("${MTP_ARGS[@]}")
fi
if [[ $AISC_PMU != 0 ]]; then
  DEFAULT_ARGS+=(--prefix-match-unit "$AISC_PMU" --enable-mamba-shared-prefix-checkpoint)
fi
# AISC_MTP=auto (only with the default arguments): the MTP head costs ~1 GiB of non-KV GPU memory plus larger KV
# blocks (20.05 MB instead of 17.83 MB per 1088 tokens), so with MTP the pool holds fewer tokens. The server must
# offer the full context (AISC_MIN_MODEL_LEN = 262144): v0.12.0 kept MTP with a shorter one on the evaluation card
# and about 8 % of the requests failed the per-request accuracy floor. Steps:
#  1. usable budget >= AISC_MTP_TRY_GIB: start with MTP and let vLLM size the pool. vLLM logs the context it can
#     serve ("Maximum concurrency for N tokens per request") during engine init, before the host store is
#     pre-faulted and the API port opens. N >= AISC_MIN_MODEL_LEN -> keep this server.
#  2. Otherwise stop it and size a second attempt from what the trial logged ("Memory after warmup: ..."):
#     pool = the blocks the full context needs (+ AISC_MTP_FIXED_SPARE), nothing more.
#     (a) The card has more free memory than vLLM's physical margin needs (the trial was limited by the budget):
#         start again with the trial's budget + the missing blocks, if that is <= AISC_MTP_REQ_MAX_GIB (23.0;
#         the process stays within it + its CUDA context).
#     (b) The card is limited by its free memory: vLLM keeps a 1 GiB margin plus its measured transient (0.89 GiB)
#         free, about 0.7 GiB more than the server needs (the fixed-pool images cand7 - cand11 ran all 86 books
#         with 0.7 - 0.9 GiB free after the pool). Start with --kv-cache-memory-bytes if the pool leaves
#         AISC_MTP_FIXED_FREE_GIB (1.15) of device memory free and (held + pool) <= AISC_MTP_FIXED_HELD_GIB (22.6),
#         and keep that server once the API port answers.
#  3. If step 2 is not possible or that server exits before it is ready: start without MTP.
# Local 3090: usable ~22.2 GiB -> MTP not tried (AISC_MTP_TRY_GIB=0 forces it: step 1 gives N = 219776, step 2 a
# pool of 253 blocks).
MTP_AUTO=0
if [[ $AISC_MTP == auto && $# -eq 0 ]]; then MTP_AUTO=1; fi
USE_DEFAULT=0
if [[ $# -eq 0 ]]; then set -- "${DEFAULT_ARGS[@]}"; USE_DEFAULT=1; fi

# GPU budget: the evaluation caps GPU memory at 24GiB (weights included), regardless of the physical card size.
# Use min(free now, GPU_BUDGET_GIB = 23.2 (23.5 up to v0.11.0; a shuffled 86-book run spiked 0.5 GiB above the usable budget, so keep 0.8 GiB under the 24 GiB cap): the server process's own CUDA context comes on top) minus a reserve of
# 0.5 GiB, expressed as a fraction of total for vLLM. vLLM puts the KV pool into what is left of that after its
# profile and warm-up, and keeps its own allowance for transient activations inside it (0.87 GiB here).
# cand37: back to 23.2 (and at most 23.0 GiB requested in step 2(a)). Another team's failure mail quotes the
# organizers' guide "A100-40GB 기준 상한 0.60": the container sees the whole card and the 24 GiB limit is checked by
# measurement, so the budget does bind there. 23.2 ran two evaluations (v0.12.0, v0.12.1) without a memory failure and
# already gives an MTP pool of about 269 blocks (253 needed); 23.6 would leave only 0.4 GiB for the observed spike.
# (cand32 - cand36 used 23.6: With MTP a block is 20.05 MB and the full 262144 context needs 241 blocks; v0.12.0 (budget 23.2) got
# between 236096 and 262143 tokens on the evaluation card, i.e. it was short by at most 24 blocks; the local 3090
# gives 203 blocks at 22.2 GiB usable, which extrapolates to ~249 at 23.1 GiB usable. Process peak observed locally
# = usable + 0.2 GiB (steady) / + 0.5 GiB (worst spike), so 23.6 stays ~0.4 GiB under the cap; v0.11.0 ran with 23.5.)
# Local 3090 (22.65 GiB free at start): MTP off -> 300 blocks, 318k tokens, full 262144 context; with 1 GiB less
# free -> 224 blocks, max-model-len 236096 (the longest dataset request is 234692 + its answer).
gpu_util() {
  python3 -c "
import torch, os, sys
free, total = torch.cuda.mem_get_info()
budget = min(free, float(os.environ.get('GPU_BUDGET_GIB', '23.2')) * 2**30)
reserve = float(os.environ.get('GPU_RESERVE_GIB', '0.5')) * 2**30
print(f'[entrypoint] GPU free {free / 2**30:.2f} of {total / 2**30:.2f} GiB at start, budget {budget / 2**30:.2f} GiB', file=sys.stderr)
print(f'{(budget - reserve) / total:.4f} {(budget - reserve) / 2**30:.3f} {free / 2**30:.3f} {total / 2**30:.4f}')"
}
read -r GPU_UTIL USABLE_GIB FREE0_GIB TOTAL_GIB < <(gpu_util)
serve() {
  vllm serve "${MODEL_PATH:-/model}" \
    --served-model-name "${SERVED_MODEL_NAME:-submission}" \
    --host 0.0.0.0 --port "${PORT:-8000}" \
    --gpu-memory-utilization "$GPU_UTIL" \
    "$@" ${VLLM_EXTRA_ARGS:-}
}
if [[ $MTP_AUTO == 1 ]]; then
  MIN_LEN=${AISC_MIN_MODEL_LEN:-262144}
  TRY_LOG=$(mktemp /tmp/aisc_mtp_try.XXXXXX)
  # mtp_try <need_ready 0|1> <server args...>: start a server in its own session (so the engine core process can be
  # stopped together with the API server). Keeps it (waits for it and exits with its status) when it offers
  # MIN_LEN tokens of context (and, with need_ready, answers on the API port); otherwise stops it, waits until its
  # GPU memory is back and returns with $verdict set.
  mtp_try() {
    local need_ready=$1; shift
    : > "$TRY_LOG"
    setsid bash -c "$(declare -f serve); $(declare -p GPU_UTIL); serve \"\$@\"" _ "$@" > >(tee -a "$TRY_LOG") 2>&1 &
    TRY_PID=$!
    trap 'kill -TERM -- -$TRY_PID 2>/dev/null; wait $TRY_PID; exit 143' TERM INT
    verdict=""
    while [[ -z $verdict ]]; do
      if ! kill -0 "$TRY_PID" 2>/dev/null; then verdict=died; break; fi
      n=$(grep -oE 'Maximum concurrency for [0-9,]+ tokens per request' "$TRY_LOG" | head -1 | grep -oE '[0-9,]+' | tr -d ,) || true
      if [[ -n $n ]]; then
        if (( n < MIN_LEN )); then verdict="short ($n)"
        elif [[ $need_ready == 0 ]]; then verdict=ok
        elif python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-8000}/v1/models', timeout=2)" 2>/dev/null; then verdict=ok
        fi
      fi
      sleep 0.5
    done
    if [[ $verdict == ok ]]; then
      echo "[entrypoint] MTP auto: MTP on, max-model-len $n"
      set +e; wait "$TRY_PID"; rc=$?; set -e
      exit $rc
    fi
    echo "[entrypoint] MTP auto: MTP engine $verdict, stopping it"
    kill -TERM -- -"$TRY_PID" 2>/dev/null || true
    for _ in $(seq 120); do kill -0 "$TRY_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- -"$TRY_PID" 2>/dev/null || true
    wait "$TRY_PID" 2>/dev/null || true
    trap - TERM INT
    # wait until the processes of the trial are gone and their GPU memory is back
    for _ in $(seq 60); do pgrep -f "vllm serve" >/dev/null || break; sleep 0.5; done
    python3 -c "
import time, torch
want = ($FREE0_GIB - 0.2) * 2**30
for _ in range(120):
    free, _t = torch.cuda.mem_get_info()
    if free >= want: break
    time.sleep(0.5)" || true
    rm -f /dev/shm/vllm_offload_*.mmap 2>/dev/null || true
  }
  if python3 -c "import sys; sys.exit(0 if $USABLE_GIB >= float('${AISC_MTP_TRY_GIB:-22.4}') else 1)"; then
    echo "[entrypoint] MTP auto: usable ${USABLE_GIB} GiB >= ${AISC_MTP_TRY_GIB:-22.4}, trying MTP (needs max-model-len >= $MIN_LEN)"
    mtp_try 0 "$@" "${MTP_ARGS[@]}" --prefill-schedule-interval "$PSI_MTP"
    # step 2: second attempt sized from what the trial measured on this card
    STEP2=$(python3 - "$TRY_LOG" "$FREE0_GIB" "$MIN_LEN" "$TOTAL_GIB" "$USABLE_GIB" <<'PYEOF' || true
import os, re, sys
log, free0, min_len, total = open(sys.argv[1], errors="replace").read(), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
usable1 = float(sys.argv[5])                                             # budget the trial ran with
G = 2 ** 30
block = int(os.environ.get("AISC_MTP_BLOCK_BYTES", "20054016"))        # 9 layers x 2228224 B per 1088 tokens
block_tokens = int(os.environ.get("AISC_MTP_BLOCK_TOKENS", "1088"))
m = re.search(r"Memory after warmup: ([0-9.]+) GiB free, ([0-9.]+) GiB committed to the KV cache, ([0-9.]+) GiB kept"
              r".*?; (\d+) KV cache blocks", log)
n = re.search(r"Maximum concurrency for ([0-9,]+) tokens per request", log)
if not m or not n:
    print("[entrypoint] MTP auto: no sizing lines in the trial log, no second attempt", file=sys.stderr); sys.exit(0)
headroom = float(m.group(1)) + float(m.group(2))                        # device memory free apart from the KV pool
kept, blocks1, n1 = float(m.group(3)), int(m.group(4)), int(n.group(1).replace(",", ""))
extra = max(blocks1 - -(-n1 // block_tokens), 0)                         # blocks a request needs besides its tokens
need = -(-min_len // block_tokens) + extra + int(os.environ.get("AISC_MTP_FIXED_SPARE", "2"))
blocks = int(os.environ.get("AISC_MTP_FIXED_BLOCKS", "0")) or need
pool = blocks * block / G
held = free0 - headroom                                                  # held by the server after warm-up
print(f"[entrypoint] MTP auto: trial {blocks1} blocks for {n1} tokens; free apart from the pool {headroom:.2f} GiB, "
      f"held {held:.2f} GiB, kept for transients {kept:.2f} GiB; the full context needs {need} blocks, "
      f"using {blocks} ({pool:.2f} GiB)", file=sys.stderr)
if blocks < need:
    sys.exit(0)
# (a) the card has room beyond vLLM's physical margin (1 GiB + kept): the trial was limited by the budget. Let vLLM
#     size the pool again with just the budget this pool needs; it then also caps torch's allocator, so the
#     process stays within that budget (+ its CUDA context).
requested = usable1 + (blocks - blocks1) * block / G + 0.05          # the trial got blocks1 with usable1
if headroom - 1.0 - kept >= pool + 0.05:
    if requested <= float(os.environ.get("AISC_MTP_REQ_MAX_GIB", "23.0")):
        print(f"sized {requested / total:.4f} {requested:.3f}")
    else:
        print(f"[entrypoint] MTP auto: would need a budget of {requested:.2f} GiB, too close to the cap", file=sys.stderr)
    sys.exit(0)
# (b) the card is limited by its free memory: a fixed pool of exactly these blocks, if enough stays free for
#     transients (a long request grows the process by ~1.1 - 1.3 GiB over the state after warm-up when that much is
#     free, and ran with 0.9 GiB in cand7 - 11) and the total stays under the cap.
by_free = headroom - float(os.environ.get("AISC_MTP_FIXED_FREE_GIB", "1.15"))
by_cap = float(os.environ.get("AISC_MTP_FIXED_HELD_GIB", "22.6")) - held
if min(by_free, by_cap) >= pool:
    print(f"fixed {blocks * block}")
else:
    print(f"[entrypoint] MTP auto: a fixed pool may take {min(by_free, by_cap):.2f} GiB, not enough", file=sys.stderr)
PYEOF
)
    read -r STEP2_MODE STEP2_VAL STEP2_REQ <<< "${STEP2:-}" || true
    if [[ $verdict != died && ${STEP2_MODE:-} == sized ]]; then
      echo "[entrypoint] MTP auto: trying MTP again with a budget of $STEP2_REQ GiB (gpu_memory_utilization $STEP2_VAL)"
      GPU_UTIL=$STEP2_VAL
      mtp_try 0 "$@" "${MTP_ARGS[@]}" --prefill-schedule-interval "$PSI_MTP"
    elif [[ $verdict != died && ${STEP2_MODE:-} == fixed ]]; then
      echo "[entrypoint] MTP auto: trying MTP with a fixed pool of $STEP2_VAL bytes"
      mtp_try 1 "$@" "${MTP_ARGS[@]}" --prefill-schedule-interval "$PSI_MTP" --kv-cache-memory-bytes "$STEP2_VAL"
    fi
    echo "[entrypoint] MTP auto: starting without MTP"
    read -r GPU_UTIL USABLE_GIB FREE0_GIB TOTAL_GIB < <(gpu_util)
  else
    echo "[entrypoint] MTP auto: usable ${USABLE_GIB} GiB < ${AISC_MTP_TRY_GIB:-22.4}, MTP off"
  fi
  AISC_MTP=0
fi
if [[ $USE_DEFAULT == 1 ]]; then
  if [[ $AISC_MTP == 1 ]]; then set -- "$@" --prefill-schedule-interval "$PSI_MTP"
  else set -- "$@" --prefill-schedule-interval "$PSI_NOMTP"; fi
fi
echo "[entrypoint] gpu_memory_utilization=$GPU_UTIL AISC_EMBED_UVA=$AISC_EMBED_UVA AISC_FORCE_PSI=$AISC_FORCE_PSI AISC_MTP=$AISC_MTP AISC_SJF=$AISC_SJF/$AISC_SJF_BOOKS ATTN_BF16=$AISC_ATTN_BF16 DCE=$AISC_DCE/$AISC_DCE_L31 TOK_REUSE=$AISC_TOK_REUSE EDF=$AISC_EDF/cap$AISC_EDF_CAP MTP_TAIL=$AISC_DCE_MTP_TAIL PMU=$AISC_PMU FINE_HITS=$AISC_FINE_HITS DETOK_SUFFIX=$AISC_DETOK_SUFFIX PRE_CKPT=$AISC_PRE_CKPT HOST_KV=${KV_OFFLOAD_GIB}GiB HOST_WARM=$AISC_HOST_WARM TPOT_GUARD=$AISC_TPOT_GUARD PRUNE=${AISC_PRUNE:-0} LOOPGUARD=${AISC_LOOPGUARD_ON:-0} args: $* ${VLLM_EXTRA_ARGS:-}"
# shellcheck disable=SC2086
exec vllm serve "${MODEL_PATH:-/model}" \
  --served-model-name "${SERVED_MODEL_NAME:-submission}" \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --gpu-memory-utilization "$GPU_UTIL" \
  "$@" ${VLLM_EXTRA_ARGS:-}
