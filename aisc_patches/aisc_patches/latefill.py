"""AISC_FILL=S — EXPERIMENTAL (not shipped): late-layer cache fill for book tokens (after POP, arXiv 2602.03295, and
RidgeFill's identity arm, arXiv 2611.09709, which reports +0.006 nats novel-token loss on this model at S=20).

What a later token can observe of a prompt token far from the end: its K/V in the attention layers and its
contribution to the recurrent state of the linear-attention layers. For such rows, layers >= S take the layer-S
residual stream as their input: they still write K/V / update the state from it, but the attention read-out, the
attention kernel and the MLP are skipped and the stream is passed on unchanged. The last AISC_FILL_MARGIN prompt
tokens and every generated token run all layers.

Phase 1 (this file): skips the MLP of layers >= S for the fill rows, and (through dce.FILL) the attention kernel
of attention layers >= S. The linear-attention core and the q/k/v/o projections still run for all rows.
Outputs change (approximation): the accuracy rule decides. Needs AISC_DCE=1. With AISC_LAB_MODE_FILE the mode word
"fill<S>" selects S per request (no word = off). An error in the per-step metadata hook disables the path for good;
the layer forward itself has no fallback (it mutates the recurrent state, so it cannot be re-run).
cand61 (2026-12-20): a chunk that starts before AISC_FILL_HEAD (2304) runs all layers, so the beginning of a prompt
(an instruction placed before the document) keeps every layer, like its end (the last AISC_FILL_MARGIN tokens).
"""
import os

from . import _log, lab_mode


def enable():
    import torch
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5DecoderLayer, Qwen3_5Model, Qwen3NextMLP
    from vllm.v1.attention.backends import flashinfer as fi

    from . import dce

    S_ENV = int(os.environ.get("AISC_FILL", "0") or 0)
    MARGIN = int(os.environ.get("AISC_FILL_MARGIN", "4096"))
    HEAD = int(os.environ.get("AISC_FILL_HEAD", "2304"))       # chunks starting before this position run all layers
    st = {"q": 0, "n": 0, "S": 0, "uses": 0, "broken": False, "layers": 0}

    def split():
        m = lab_mode()
        if m is None:
            return S_ENV
        for w in m:
            if w.startswith("fill") and w[4:].isdigit():
                return int(w[4:])
        return 0

    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        md = orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        st["q"] = 0
        dce.FILL["S"] = 0
        if st["broken"]:
            return md
        try:
            S = split()
            if S > 0 and md.num_prefills == 1 and md.num_prefill_tokens >= 256:
                r = common_attn_metadata.num_reqs - 1                    # prefills are at the back of the batch
                npages = int(self.paged_kv_indptr.np[r + 1] - self.paged_kv_indptr.np[r])
                L = (npages - 1) * self.page_size + int(self.paged_kv_last_page_len.np[r])
                if dce.REMAINING.get(L, 0) >= MARGIN and L - md.num_prefill_tokens >= HEAD:
                    st["q"], st["n"], st["S"] = md.num_prefill_tokens, common_attn_metadata.num_actual_tokens, S
                    dce.FILL["S"] = S
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("fill: disabled after build error %r", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
    o_layer = Qwen3_5DecoderLayer.forward
    o_model = Qwen3_5Model.forward

    def model_forward(self, *a, **kw):
        if not getattr(self, "_aisc_fill_idx", False):
            for i, layer in enumerate(self.layers):
                layer._aisc_idx = i
            self._aisc_fill_idx = True
        try:
            return o_model(self, *a, **kw)
        finally:
            if st["q"]:
                st["uses"] += 1
                if st["uses"] in (1, 100, 1000, 10000):
                    _log("fill: active (chunk #%d, split S=%d, %d of %d rows filled, %d layer calls shortened so far)",
                         st["uses"], st["S"], st["q"], st["n"], st["layers"])
            st["q"] = 0                 # one main-model forward per step; the MTP head must not see the mask
            dce.FILL["S"] = 0

    def layer_forward(self, hidden_states, residual, positions, **kw):
        q = st["q"]
        if (not q or st["broken"] or getattr(self, "_aisc_idx", -1) < st["S"] or residual is None or kw
                or hidden_states.shape[0] != st["n"] or self.use_attn_reduce_scatter_for_moe
                or torch.cuda.is_current_stream_capturing()):
            return o_layer(self, hidden_states, residual, positions, **kw)
        n = st["n"]
        nd = n - q                                                      # decode rows come first
        is_gdn = self.layer_type == "linear_attention"
        in_proj = self.linear_attn.in_proj_qkvz if is_gdn else self.self_attn.qkv_proj
        # stream += previous sub-layer output (zero for rows filled by an earlier layer); x = norm(stream)
        in_proj_input, h, residual = self.input_layernorm.forward_fused(hidden_states, residual, in_proj, write_y=is_gdn)
        if is_gdn:
            h = self.linear_attn.forward_cuda(h, qkvz_input=in_proj_input)          # updates the recurrent state
        else:
            h = self.self_attn(hidden_states=h if in_proj_input is None else in_proj_input, positions=positions)  # writes K/V
        st["layers"] += 1
        if nd == 0:
            return h.zero_(), residual                                  # nothing else in this layer is observable
        hd, rd = h[:nd], residual[:nd]
        if self.layer_scale:
            hd = hd * (self.attn_layer_scale.to(hd.dtype)[0] + 1)
        gate_up = self.mlp.gate_up_proj if isinstance(self.mlp, Qwen3NextMLP) else None
        mlp_input, hd, rd2 = self.post_attention_layernorm.forward_fused(hd, rd, gate_up)
        if rd2 is not rd and rd2.data_ptr() != rd.data_ptr():
            residual[:nd] = rd2
        od = self.mlp(hd if mlp_input is None else mlp_input)
        if self.layer_scale:
            od = od * (self.ffn_layer_scale.to(od.dtype)[0] + 1)
        h[nd:] = 0
        h[:nd] = od
        return h, residual

    def safe_layer_forward(self, hidden_states, residual, positions, **kw):
        return layer_forward(self, hidden_states, residual, positions, **kw)

    Qwen3_5Model.forward = model_forward
    Qwen3_5DecoderLayer.forward = safe_layer_forward
