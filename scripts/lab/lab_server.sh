#!/usr/bin/env bash
# Development server for run-time A/B: cand5 image + the working-tree plugin mounted, no host offload, dev endpoints
# (/reset_prefix_cache), and a mode file whose words switch patches per request (aisc_patches.lab_mode).
# usage: lab_server.sh "<extra docker -e args>"     env: KVB (KV bytes, default 4 GiB), MML (max model len)
ROOT=/home/yax/Desktop/samsung_2627
cd $ROOT
docker rm -f alab >/dev/null 2>&1
mkdir -p results/labmode; echo "" > results/labmode/mode
docker run -d --name alab --gpus all --shm-size 16g -v $ROOT/models/Qwen3.5-9B:/model:ro \
  -v $ROOT/aisc2627/aisc_patches/aisc_patches:/usr/local/lib/python3.12/dist-packages/aisc_patches:ro \
  -v $ROOT/results/labmode:/labmode:ro -e AISC_LAB_MODE_FILE=/labmode/mode -e VLLM_SERVER_DEV_MODE=1 \
  -e GPU_RESERVE_GIB=${RESERVE:-0.3} -e PORT=8011 -p 8011:8011 $1 aisc2627:cand5 \
  --language-model-only --max-model-len ${MML:-212000} --max-num-batched-tokens 2176 --max-cudagraph-capture-size 32 \
  --max-num-seqs 16 --kv-cache-dtype fp8 --kv-cache-memory-bytes ${KVB:-4294967296} \
  --prefill-schedule-interval 2 ${EXTRA_ARGS:-} --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_K:-1}}" >/dev/null
until curl -sf localhost:8011/v1/models >/dev/null; do sleep 5; docker ps -q -f name=alab | grep -q . || { docker logs alab 2>&1 | tail -30; exit 1; }; done
echo ready
