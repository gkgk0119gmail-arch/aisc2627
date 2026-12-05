FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
COPY aisc_patches /opt/aisc_patches
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/aisc_patches
COPY entrypoint.sh /opt/submission/entrypoint.sh
RUN chmod +x /opt/submission/entrypoint.sh
# Build-time default for MTP speculative decoding (entrypoint reads AISC_MTP; cand3 image = 0, cand4 image = 1)
ARG AISC_MTP_DEFAULT=1
ENV AISC_MTP=${AISC_MTP_DEFAULT}
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
