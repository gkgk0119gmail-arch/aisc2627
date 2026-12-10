"""AISC_PRE_CKPT=1: keep one more reusable recurrent-state checkpoint, one cache block below the last block boundary.

For the linear-attention (recurrent) layers a later request can resume only at a position whose state was kept.
During a cold prefill the engine keeps the state at two positions of the prompt: the last cache-block boundary
F = floor(L / 1088) * 1088 and the last 64-token boundary of the prompt; the state at every other chunk end is
transient (its slot is overwritten by the next chunk).

A sibling shares the book text (P tokens) but not the question, so it can use a kept state only at a position <= P.
If the first request's question crosses a block boundary (P < F), neither kept position qualifies: the attention
layers match up to P, the recurrent layers match nothing, and the engine computes the sibling from token 0 -- the
whole book a second time (traced: book 55, summary 90309 tokens, F = 90304, P = 90240..90303: the first sibling
recomputes 90240 tokens, 63 s here, and the other four wait for it; 4 of 86 books when the summary comes first,
about one in four books if a longer question comes first).

Upstream already keeps the state at one extra position per request, `request.shared_prefix_boundary` (set for a
sibling whose attention match is deeper than its state match). A cold request has no such position. This patch gives
it one: B = F - 1088 (the block boundary below the last one). The scheduler then ends a chunk at B and the state there
is kept, so a sibling whose shared text ends anywhere in the last 1088+ tokens resumes at B (at most two blocks to
recompute) and registers the exact junction for the following siblings, as it does today from F.

Scheduling only: which chunk boundaries a prefill uses and which states are kept. Any error disables the patch.
"""


def enable(_log, min_prompt=4096):
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_split = Scheduler._mamba_block_aligned_split
    st = {"broken": False, "n": 0}

    def split(self, request, num_new_tokens, *a, **kw):
        if not st["broken"]:
            try:
                n_prompt = request.num_prompt_tokens
                if (request.shared_prefix_boundary == 0 and n_prompt >= min_prompt
                        and request.num_output_tokens == 0 and self.mamba_shared_prefix_checkpoint):
                    bs = self.cache_config.block_size
                    b = (n_prompt // bs - 1) * bs
                    loc = a[0] if a else kw.get("num_new_local_computed_tokens", 0)
                    ext = a[1] if len(a) > 1 else kw.get("num_external_computed_tokens", 0)
                    start = request.num_computed_tokens + loc + ext
                    if b > start:
                        request.shared_prefix_boundary = b
                        st["n"] += 1
                        if st["n"] in (1, 2, 10, 100, 1000):
                            _log("pre_ckpt: #%d extra state checkpoint at %d (prompt %d, start %d)", st["n"], b, n_prompt, start)
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("pre_ckpt: disabled after error %r", e)
        return orig_split(self, request, num_new_tokens, *a, **kw)

    Scheduler._mamba_block_aligned_split = split
