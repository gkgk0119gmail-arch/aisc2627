#!/usr/bin/env bash
# Local eval emulation: start image like the organizers do, wait for readiness, run client bench, collect logs.
# usage: [DOCKER_ARGS=...] [START_ONLY=1 | SINGLE=1] scripts/bench.sh <image> <run_name> [server args...]
#   TIME_SCALE=k: stretch arrival times by k (scripts/bench_scaled.py) to emulate the faster eval GPU
#   RATE, BOOKS, NEXT, BLANK, ORDER=book|interleave|shuffle, BURST=n: scenario knobs, see scripts/bench_scaled.py
#   KEEP=1: leave the container running on exit (remove later with `docker rm -f aisc_bench`)
#   SINGLE=1: instead of the Poisson bench, run scripts/single_run.py (one request at a time) -> single.json
set -euo pipefail
IMAGE=$1; RUN=$2; shift 2
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}          # samsung_2627/
OUT=$ROOT/results/$RUN
PORT=${PORT:-8000}
NAME=aisc_bench
mkdir -p "$OUT"

docker rm -f $NAME >/dev/null 2>&1 || true
GPU_IDLE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
echo "[bench.sh] idle GPU mem used (other procs): ${GPU_IDLE} MiB" | tee "$OUT/run.log"

T0=$(date +%s)
docker run -d --name $NAME --gpus all --cap-drop ALL --shm-size 64g \
  -v "$ROOT/models/Qwen3.5-9B:/model:ro" \
  -e MODEL_PATH=/model -e SERVED_MODEL_NAME=submission -e PORT=$PORT \
  -p $PORT:$PORT ${DOCKER_ARGS:-} "$IMAGE" "$@" >/dev/null

# GPU memory sampler (1s)
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -l 1 > "$OUT/gpu_mem.csv" &
SAMPLER=$!
cleanup() { kill $SAMPLER 2>/dev/null || true; docker logs $NAME > "$OUT/server.log" 2>&1 || true; [[ ${KEEP:-0} == 1 ]] || docker rm -f $NAME >/dev/null 2>&1 || true; }
trap cleanup EXIT

# Readiness: /v1/models + 1 token generation, within 15 min
READY=0
while (( $(date +%s) - T0 < 900 )); do
  if ! docker ps -q -f name=^/$NAME$ | grep -q .; then echo "[bench.sh] container exited during startup" | tee -a "$OUT/run.log"; break; fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && \
     curl -sfN "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
       -d '{"model":"submission","prompt":"Hello","max_tokens":1,"temperature":0,"stream":true}' | grep -q '^data: {'; then
    READY=1; break
  fi
  sleep 5
done
T_READY=$(( $(date +%s) - T0 ))
echo "[bench.sh] ready=$READY startup_s=$T_READY" | tee -a "$OUT/run.log"
[[ $READY == 1 ]] || exit 1
if [[ ${START_ONLY:-0} == 1 ]]; then nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/[bench.sh] GPU mem after ready: /" | tee -a "$OUT/run.log"; exit 0; fi

cd "$ROOT/2627"
if [[ ${SINGLE:-0} == 1 ]]; then
  "$ROOT/.venv/bin/python" "$ROOT/aisc2627/scripts/single_run.py" "http://127.0.0.1:$PORT" "$ROOT/models/Qwen3.5-9B" "$OUT/single.json" ${SINGLE_IDS:-} 2>&1 | tee -a "$OUT/run.log"
  exit 0
fi
"$ROOT/.venv/bin/python" "$ROOT/aisc2627/scripts/bench_scaled.py" --base-url "http://127.0.0.1:$PORT" \
  --tokenizer "$ROOT/models/Qwen3.5-9B" --out "$OUT" 2>&1 | tee -a "$OUT/run.log"

PEAK=$(awk -F', ' 'BEGIN{m=0}{if($2+0>m)m=$2+0}END{print m}' "$OUT/gpu_mem.csv")
echo "[bench.sh] peak GPU mem used: ${PEAK} MiB (incl. ${GPU_IDLE} MiB idle) -> server ~$((PEAK-GPU_IDLE)) MiB" | tee -a "$OUT/run.log"
