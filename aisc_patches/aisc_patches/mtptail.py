"""AISC_DCE_MTP_TAIL=1 — EXPERIMENTAL: dead-computation elimination, level 3 (exact; main model and drafts unchanged).

On a prefill step where no request needs a draft, vLLM still runs the whole MTP head over every row "only to keep
the drafter KV in sync" (speculator._prefill(skip_sample=True) returns right after the forward). The only thing the
future can observe of that pass is the K/V the MTP layer writes, and those are computed from the layer *input*.
So for these steps the layer's post-attention norm, its MLP (3 of the head's GEMMs) and the head's final norm are
dead. This patch runs the pass up to the K/V write and stops: fused pre-fc norms, fc, input norm, qkv projection,
K/V write (the attention kernel itself is already skipped by AISC_DCE level 1).
Found by a source audit (papers/audit-prefill-path.md): ~2.3 % of a prefill chunk's GEMM FLOPs.
With AISC_LAB_MODE_FILE the mode word "dce3" switches it per request. Any error disables it for good.
"""
import os

from . import _log, lab_mode


def enable():
    import torch
    from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms
    from vllm.models.qwen3_5.nvidia.mtp import Qwen3_5MultiTokenPredictor
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

    st = {"skip": False, "broken": False, "n": 0}
    o_prefill = TargetDependentARSpeculator._prefill
    o_forward = Qwen3_5MultiTokenPredictor.forward

    def _prefill(self, *a, **kw):
        try:
            mode = kw.get("cudagraph_runtime_mode")
            m = lab_mode()
            st["skip"] = (kw.get("skip_sample") is True and not st["broken"]
                          and (mode is None or getattr(mode, "name", "") == "NONE")      # eager only
                          and getattr(self, "pcp_manager", None) is None
                          and (m is None or "dce3" in m))
        except Exception as e:  # noqa: BLE001
            st["skip"] = False
            st["broken"] = True
            _log("mtptail: disabled after error %r", e)
        try:
            return o_prefill(self, *a, **kw)
        finally:
            st["skip"] = False

    def forward(self, input_ids, positions, hidden_states, intermediate_tensors=None, inputs_embeds=None,
                spec_step_idx=0):
        if (not st["skip"] or intermediate_tensors is not None or torch.cuda.is_current_stream_capturing()):
            return o_forward(self, input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds,
                             spec_step_idx)
        layer = self.layers[spec_step_idx % self.num_mtp_layers]
        if layer.use_attn_reduce_scatter_for_moe or layer.layer_type != "full_attention":
            return o_forward(self, input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds,
                             spec_step_idx)
        st["skip"] = False                                   # one head forward per prefill pass
        try:
            # --- identical to upstream up to the K/V write (no in-place update of the caller's tensors) ---
            emb = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            h = fused_pre_fc_norms(emb, hidden_states, self.pre_fc_norm_embedding.weight,
                                   self.pre_fc_norm_hidden.weight, self.pre_fc_norm_embedding.variance_epsilon)
            h = self.fc(h)
            in_proj_input, x, residual = layer.input_layernorm.forward_fused(h, None, layer.self_attn.qkv_proj)
            layer.self_attn(hidden_states=x if in_proj_input is None else in_proj_input, positions=positions)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("mtptail: disabled after error %r; running the full head", e)
            return o_forward(self, input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds,
                             spec_step_idx)
        # --- dead from here on: attention output, post-attention norm, MLP, final norm (nobody reads the result) ---
        st["n"] += 1
        if st["n"] in (1, 100, 1000, 10000):
            _log("mtptail: active (pass #%d, %d rows; MTP MLP and norms skipped)", st["n"], h.shape[0])
        return residual

    Qwen3_5MultiTokenPredictor.forward = forward
    TargetDependentARSpeculator._prefill = _prefill
