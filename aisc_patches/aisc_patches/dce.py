"""AISC_DCE: dead-computation elimination for chunked prefill ("only compute what the future can observe").

What the future can observe of a prompt token that is not the last one of its prompt:
  * its K/V in every full-attention layer (computed from the layer *input*), and the recurrent state of the
    linear-attention layers -> everything up to the input of the last layer is live;
  * nothing else. The LM head is evaluated for the last prompt token only.

Level 1 (exact, drafts unchanged). The MTP head is one decoder layer on top of the final hidden states. Its K/V
  are computed from its input, its attention *output* is used only to draft a token at the last position of a
  request. For a non-final prefill chunk no draft is used (vLLM already passes num_speculative_tokens=0 there and
  runs the head "only to keep the drafter KV in sync"), so the MTP attention kernel over the whole context is
  dead for these rows: 1 of the 9 attention kernel calls per chunk.

Level 2 (AISC_DCE_L31=margin; outputs exact, drafts approximate). The last main layer's attention output and MLP
  feed only (a) the LM head at the last prompt token and (b) the MTP head's K/V for this token. For chunks that
  end more than `margin` tokens before the end of the prompt the last layer's attention kernel is skipped, so the
  MTP K/V of far-away book tokens are computed from an approximate hidden state. Main-model outputs cannot
  change; only the MTP acceptance rate can.

The scheduler tells us how many prompt tokens remain after each scheduled chunk (keyed by the sequence length
the attention metadata builder sees). Unknown chunks are treated as final (nothing skipped).
"""
import os

from . import _log, lab_mode

REMAINING = {}   # sequence length after a scheduled prefill chunk -> prompt tokens still to come (also read by attn_i8)
FILL = {"S": 0}  # set per step by latefill: main attention layers with index >= S are dead for this prefill chunk


def enable():
    import torch
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from vllm.v1.attention.backends import flashinfer as fi
    from vllm.v1.core.sched.scheduler import Scheduler

    MIN_Q = int(os.environ.get("AISC_DCE_MIN_Q", "256"))
    L31 = int(os.environ.get("AISC_DCE_L31", "0"))          # 0 = level 1 only; else margin in tokens
    NO_MTP = os.environ.get("AISC_DCE_MTP", "1") != "1"     # lab switch: keep the MTP kernel (level 2 alone)
    MTP_OFF = os.environ.get("AISC_DCE_MTP_OFF") == "1"     # lab switch: how much does the MTP attention matter?
    st = {"broken": False, "kind": 0, "remaining": REMAINING, "n": [0, 0, 0], "names": {}}

    # ---- scheduler: prompt tokens still to come after each scheduled prefill chunk -------------------------
    orig_schedule = Scheduler.schedule

    def schedule(self, *a, **kw):
        out = orig_schedule(self, *a, **kw)
        try:
            rem = st["remaining"]
            if len(rem) > 64:
                rem.clear()
            for rid, n in out.num_scheduled_tokens.items():
                if n < MIN_Q:
                    continue
                r = self.requests.get(rid)
                if r is None:
                    continue
                L = r.num_computed_tokens                        # already advanced by _update_after_schedule
                left = r.num_prompt_tokens - L if r.is_prefill_chunk else 0
                rem[L] = min(left, rem.get(L, left))             # two requests at the same length: be conservative
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("dce: disabled after scheduler error %r", e)
        return out

    Scheduler.schedule = schedule

    # ---- which attention layer is running ------------------------------------------------------------------
    orig_forward = fi.FlashInferImpl.forward

    def kind_of(impl, layer):
        k = getattr(impl, "_aisc_kind", None)
        if k is None:
            name = getattr(layer, "layer_name", "") or ""
            k = 1 if "mtp" in name else 0
            st["names"][name] = k
            impl._aisc_kind = k
            # the last main full-attention layer = the highest-numbered non-MTP layer seen so far
            main = sorted((n for n, v in st["names"].items() if "mtp" not in n),
                          key=lambda n: [int(x) for x in n.replace(".", " ").split() if x.isdigit()])
            st["last_main"] = main[-1] if main else None
            impl._aisc_name = name
            nums = [int(x) for x in name.replace(".", " ").split() if x.isdigit()]
            impl._aisc_lidx = nums[0] if nums and k == 0 else -1
        if k == 0 and L31 and impl._aisc_name == st.get("last_main") and st.get("frozen"):
            return 2
        return k

    def forward(self, layer, *a, **kw):
        st["kind"] = k = kind_of(self, layer)
        st["lidx"] = self._aisc_lidx
        if k == 1 and MTP_OFF:   # lab: the MTP head without any attention (also inside captured CUDA graphs)
            out = kw["output"] if "output" in kw else a[5]
            out.zero_()
            st["kind"] = 0
            return out
        try:
            return orig_forward(self, layer, *a, **kw)
        finally:
            st["kind"] = 0

    fi.FlashInferImpl.forward = forward

    # ---- per-step wrapper stand-in -------------------------------------------------------------------------
    class Dce(BatchPrefillWithPagedKVCacheWrapper):
        def run(self, q, kv, *args, **kw):
            kind, left = st["kind"], self._aisc_left
            m = lab_mode()
            if m is None:
                dead = (kind == 1 and not NO_MTP) or (kind == 2 and left >= L31)
            else:
                dead = (kind == 1 and "dce1" in m) or (kind == 2 and "dce2" in m and left >= L31)
            if FILL["S"] > 0 and kind != 1 and st.get("lidx", -1) >= FILL["S"]:
                dead = True                                       # late-layer fill: only the K/V write of this layer is live
                kind = 2
            if not dead or st["broken"]:
                return self._aisc_inner.run(q, kv, *args, **kw)
            st["n"][kind] += 1
            out = kw.get("out")
            if out is None:
                return torch.zeros_like(q)
            out.zero_()
            return out

    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        md = orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        if st["broken"]:
            return md
        try:
            p = md.prefill
            if (md.num_prefills != 1 or not isinstance(p, fi.FIPrefill) or md.num_prefill_tokens < MIN_Q
                    or not isinstance(p.wrapper, BatchPrefillWithPagedKVCacheWrapper)):
                return md
            r = common_attn_metadata.num_reqs - 1                # prefills are at the back of the batch
            npages = int(self.paged_kv_indptr.np[r + 1] - self.paged_kv_indptr.np[r])
            L = (npages - 1) * self.page_size + int(self.paged_kv_last_page_len.np[r])
            left = st["remaining"].get(L, 0)
            if left <= 0:
                return md
            if not st.get("frozen"):                             # all layers have been seen by the first real prefill
                st["frozen"] = True
                _log("dce: active; MTP layers %s, last main layer %s, level-2 margin %d",
                     [n for n, v in st["names"].items() if v == 1], st.get("last_main"), L31)
            inner = p.wrapper
            proxy = object.__new__(Dce)
            proxy.__dict__.update(inner.__dict__)
            proxy._aisc_inner = inner
            proxy._aisc_left = left
            md.prefill = fi.FIPrefill(wrapper=proxy)
            st["steps"] = st.get("steps", 0) + 1
            if st["steps"] in (50, 500, 5000, 50000):
                _log("dce: %d chunks; skipped kernels: MTP %d, last layer %d", st["steps"], st["n"][1], st["n"][2])
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("dce: disabled after build error %r", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
