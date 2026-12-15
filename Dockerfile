FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
COPY aisc_patches /opt/aisc_patches
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/aisc_patches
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
# cand14: per-request TPOT budget in the scheduler (AISC_C14_DEFAULT=1)
ARG AISC_C14_DEFAULT=0
ENV AISC_TPOT_GUARD=${AISC_C14_DEFAULT}
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
