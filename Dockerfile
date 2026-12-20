FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
COPY aisc_patches /opt/aisc_patches
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/aisc_patches
# CPU attention kernel for decode rows (AISC_CPUATTN): AVX2 + FMA only, as on the evaluation's EPYC 7543
RUN gcc -O3 -mavx2 -mfma -shared -fPIC -pthread \
      -o "$(python3 -c 'import aisc_patches, os; print(os.path.dirname(aisc_patches.__file__))')/libcpuattn.so" \
      /opt/aisc_patches/aisc_patches/cpuattn.c -lm
COPY entrypoint.sh /opt/submission/entrypoint.sh
RUN chmod +x /opt/submission/entrypoint.sh
# Build-time default for MTP speculative decoding (entrypoint reads AISC_MTP; cand3 image = 0, cand4 image = 1)
ARG AISC_MTP_DEFAULT=1
ENV AISC_MTP=${AISC_MTP_DEFAULT}
# Gated urgency admission (cand5 image = 1; cand4 = 0)
ARG AISC_SJF_DEFAULT=0
ENV AISC_SJF=${AISC_SJF_DEFAULT}
# cand6 compute patches: bf16 dequant-once attention + dead-computation elimination + tokenization reuse (cand6 = 1)
ARG AISC_FAST_DEFAULT=0
ENV AISC_ATTN_BF16=${AISC_FAST_DEFAULT} AISC_DCE=${AISC_FAST_DEFAULT} AISC_TOK_REUSE=${AISC_FAST_DEFAULT}
# cand8: deadline-ordered admission + MTP tail skip (AISC_C8_DEFAULT=1), finer prefix hits (AISC_PMU_DEFAULT=64)
ARG AISC_C8_DEFAULT=0
ENV AISC_EDF=${AISC_C8_DEFAULT} AISC_DCE_MTP_TAIL=${AISC_C8_DEFAULT}
ARG AISC_PMU_DEFAULT=0
ENV AISC_PMU=${AISC_PMU_DEFAULT}
# cand9: sibling resume at the shared-prefix junction (AISC_C9_DEFAULT=1), deadline cap in seconds (0 = off)
ARG AISC_C9_DEFAULT=0
ENV AISC_FINE_HITS=${AISC_C9_DEFAULT}
ARG AISC_EDF_CAP_DEFAULT=0
ENV AISC_EDF_CAP=${AISC_EDF_CAP_DEFAULT}
# cand10: short detokenizer prefill (AISC_C10_DEFAULT=1)
ARG AISC_C10_DEFAULT=0
ENV AISC_DETOK_SUFFIX=${AISC_C10_DEFAULT}
# cand11: extra recurrent-state checkpoint for siblings (AISC_C11_DEFAULT=1)
ARG AISC_C11_DEFAULT=0
ENV AISC_PRE_CKPT=${AISC_C11_DEFAULT}
# cand31: first K generated tokens in one SSE chunk (AISC_FIRST_CHUNK_DEFAULT=8)
ARG AISC_FIRST_CHUNK_DEFAULT=0
ENV AISC_FIRST_CHUNK=${AISC_FIRST_CHUNK_DEFAULT}
# cand12: larger host KV store where the container allows it (AISC_STORE_TARGET_DEFAULT=256; 64 = as before)
ARG AISC_STORE_TARGET_DEFAULT=64
ENV KV_OFFLOAD_TARGET_GIB=${AISC_STORE_TARGET_DEFAULT}
# cand12: admit requests whose book is in the host store ahead of cold books when it fits (AISC_C12_DEFAULT=1)
ARG AISC_C12_DEFAULT=0
ENV AISC_HOST_WARM=${AISC_C12_DEFAULT}
# cand36: synchronize the device around engine steps that copy recurrent-state blocks (AISC_COPY_SYNC_DEFAULT=phase).
# Works around a timing race that kills the engine with an illegal memory access (Xid 31) when a request resumes at
# a cached junction while another one prefills; the copy steps are rare (about 4 per minute), so the cost is nil.
# Requests in flight at such a crash end with an empty stream, which the evaluation client scores as 0 accuracy.
ARG AISC_COPY_SYNC_DEFAULT=0
ENV AISC_COW_DIAG=${AISC_COPY_SYNC_DEFAULT}
# cand38: windowed prefill attention for the middle of long prompts (AISC_ATTN_WIN_DEFAULT=<window tokens>, 0 = exact).
# An approximation: see aisc_patches/attn_seg.py. The last 4096 prompt tokens and all decode steps stay dense.
ARG AISC_ATTN_WIN_DEFAULT=0
ENV AISC_ATTN_WIN=${AISC_ATTN_WIN_DEFAULT}
# cand56: sampled far-context prefill attention (AISC_ATTN_SP_DEFAULT=<stride>, 0 = exact). Prompts of 32k+ tokens
# only; the first 1024 and the last 4352 tokens, the last 4096 prompt rows and all decode steps stay dense.
ARG AISC_ATTN_SP_DEFAULT=0
ENV AISC_ATTN_SP=${AISC_ATTN_SP_DEFAULT}
# cand61: late-layer fill (AISC_FILL_DEFAULT=<first skipped layer>, 0 = off): prefill chunks that start >= 2304 tokens
# into the prompt and end >= 4096 tokens before its end skip the MLP and attention read-out of layers >= S
# (token-wise dynamic compute, allowed 12-18); K/V and recurrent states are still written in every layer.
ARG AISC_FILL_DEFAULT=0
ENV AISC_FILL=${AISC_FILL_DEFAULT}
# cand14: per-request TPOT budget in the scheduler (AISC_C14_DEFAULT=1)
ARG AISC_C14_DEFAULT=0
ENV AISC_TPOT_GUARD=${AISC_C14_DEFAULT}
ARG AISC_CPUATTN_DEFAULT=
ENV AISC_CPUATTN=${AISC_CPUATTN_DEFAULT}
# cand40: selection of the prompt text before tokenization (AISC_PRUNE_DEFAULT=<share of a long prompt's middle part
# that is kept>, 0 = off). Allowed by the organizers' Q&A answer of 2026-12-16 ("Pre-Layer-0 Token Pruning");
# see aisc_patches/prune.py. Nothing inside the model is skipped.
ARG AISC_PRUNE_DEFAULT=0
ENV AISC_PRUNE=${AISC_PRUNE_DEFAULT}
# cand49: AISC_PRUNE_ONLY_DEFAULT=sum applies the selection to plain whole-document summary tasks only; every other
# request keeps its complete prompt (v0.14.0 failed the per-request accuracy floor on the undisclosed tasks).
ARG AISC_PRUNE_ONLY_DEFAULT=
ENV AISC_PRUNE_ONLY=${AISC_PRUNE_ONLY_DEFAULT}
ARG AISC_PRUNE_MODE_DEFAULT=sal
ENV AISC_PRUNE_MODE=${AISC_PRUNE_MODE_DEFAULT}
# cand40: repetition guard as a vLLM logits processor (AISC_LOOPGUARD_DEFAULT=1); see aisc_patches/loopguard.py
ARG AISC_LOOPGUARD_DEFAULT=0
ENV AISC_LOOPGUARD_ON=${AISC_LOOPGUARD_DEFAULT}
# cand43: second look (AISC_RECHECK_DEFAULT=<gap>, 0 = off): when the first generated token of a request that was
# answered from a selection of its prompt is a near tie (top-1 minus top-2 probability below the gap), the response
# is generated from the complete original prompt instead; see aisc_patches/recheck.py.
ARG AISC_RECHECK_DEFAULT=0
ENV AISC_RECHECK=${AISC_RECHECK_DEFAULT}
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
