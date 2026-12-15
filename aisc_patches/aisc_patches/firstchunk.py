"""AISC_FIRST_CHUNK=K: send the first K generated tokens of a streamed request as one SSE chunk.

The first chunk is held until K tokens exist (or the request finishes); after it every token is streamed as
before. All text is real model output, nothing is sent early or padded, and TTFT becomes later by K-1 decode
steps. The organizers confirmed on 2026-12-12 (Q&A, question of 2026-12-11) that buffering the first N (e.g. 4-8)
generated tokens into one chunk is allowed.

Why: the client computes TPOT = (done - first chunk) / (output tokens - 1). The reference server (vLLM 0.34) sends
the first chunk of a long prompt tens of ms late (it primes the streaming detokenizer with the whole prompt) and the
tokens generated meanwhile arrive together, so its TPOT for answers of a few tokens is far below a decode step. With
AISC_DETOK_SUFFIX this image no longer has that delay and streamed every token separately, which made short
answers look slow against 10x the reference.
"""
import os


def enable(_log):
    import vllm.v1.engine.output_processor as op
    from vllm.sampling_params import RequestOutputKind

    k_first = int(os.environ.get("AISC_FIRST_CHUNK", "8"))
    if k_first <= 1:
        return
    orig = op.RequestState.make_request_output
    st = {"held": 0, "first": 0}

    def make_request_output(self, new_token_ids, pooling_output, finish_reason, stop_reason, *args, **kwargs):
        try:
            if (not getattr(self, "_aisc_first_sent", False) and pooling_output is None
                    and self.detokenizer is not None and self.output_kind == RequestOutputKind.DELTA
                    and self.stream_interval == 1 and kwargs.get("error") is None):
                n = self.detokenizer.num_output_tokens()
                if finish_reason is None and n < k_first:
                    st["held"] += 1
                    return None  # the detokenizer keeps the text; it goes out with the first chunk
                self._aisc_first_sent = True
                new_token_ids = list(self.detokenizer.output_token_ids)
                self.sent_tokens_offset = n
                st["first"] += 1
                if st["first"] <= 3 or st["first"] % 200 == 0:
                    _log("first_chunk: request #%d first chunk carries %d tokens (finished=%s)", st["first"], n,
                         finish_reason is not None)
        except Exception as e:  # noqa: BLE001  never break streaming
            if not st.get("warned"):
                st["warned"] = True
                _log("first_chunk: disabled for a request (%r)", e)
            self._aisc_first_sent = True
        return orig(self, new_token_ids, pooling_output, finish_reason, stop_reason, *args, **kwargs)

    op.RequestState.make_request_output = make_request_output
    _log("patch enabled: AISC_FIRST_CHUNK=%d (first %d generated tokens go out as one chunk)", k_first, k_first)
