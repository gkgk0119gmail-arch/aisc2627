"""AISC_DETOK_SUFFIX=1: prime the streaming detokenizer with the end of the prompt instead of the whole prompt.

Upstream builds each request's `tokenizers.decoders.DecodeStream` with all prompt token ids ("native prefill").
The stream decodes that prefill on its first step - twice (prefix, then prefix + first token) - before it drops
everything but the new token. For a 120k-token prompt that is ~55 ms of the API server's event loop, spent between
the engine handing over the first token and the client seeing it (measured: 51-60 ms on every request of a
105-120k-token book, <1 ms on later tokens).

The text a decode stream emits for new tokens only depends on the prefill through "decode(prefill + new) minus
decode(prefill)". With a byte-level decoder the decoded string is the UTF-8 (lossy) reading of the concatenated
token bytes, so any suffix of the prompt that decodes to valid text on its own (no replacement character: it starts
and ends on a character boundary) gives exactly the same emitted text and leaves the stream in exactly the same
state after its first emission. The suffix is the shortest one of at least AISC_DETOK_SUFFIX_MIN (default 16)
tokens that decodes cleanly; if none up to 64 tokens does, or the tokenizer's decoder is not byte-level, or
anything fails, the request keeps the upstream stream. (Older vLLM releases primed the stream the same way, with
the last >= 4 cleanly decoding prompt tokens.)
"""
import json
import os


class _Req:
    """What FastIncrementalDetokenizer.__init__ reads from the request, with a shortened prompt."""

    __slots__ = ("_r", "prompt_token_ids")

    def __init__(self, r, ids):
        self._r = r
        self.prompt_token_ids = ids

    def __getattr__(self, name):
        return getattr(self._r, name)


def pick_suffix(tok, ids, n_min, n_max):
    """Shortest suffix of >= n_min tokens that decodes without a replacement character, or None."""
    for n in range(n_min, n_max + 1):
        suffix = ids[-n:]
        if "�" not in tok.decode(suffix, skip_special_tokens=False):
            return suffix
    return None


def enable(_log):
    from vllm.v1.engine import detokenizer as D

    cls = D.FastIncrementalDetokenizer
    orig_init = cls.__init__
    n_min = max(int(os.environ.get("AISC_DETOK_SUFFIX_MIN", "16")), 4)
    n_max = max(64, n_min)
    st = {"n": 0, "kept": 0, "broken": False, "ok": {}}

    def byte_level(tok):
        k = id(tok)
        v = st["ok"].get(k)
        if v is None:
            try:
                dec = json.loads(tok.to_str()).get("decoder") or {}
                v = dec.get("type") == "ByteLevel"
            except Exception:  # noqa: BLE001
                v = False
            st["ok"][k] = v
            if not v:
                _log("detok_suffix: decoder is not byte-level; upstream priming kept")
        return v

    def __init__(self, tokenizer, request):
        short = None
        if not st["broken"]:
            try:
                ids = request.prompt_token_ids
                tok = tokenizer._tokenizer
                if ids is not None and len(ids) > 4 * n_max and byte_level(tok):
                    suffix = pick_suffix(tok, ids, n_min, n_max)
                    if suffix is not None:
                        short = _Req(request, list(suffix))
                    else:
                        st["kept"] += 1
                        if st["kept"] in (1, 10, 100):
                            _log("detok_suffix: no clean suffix (#%d); upstream priming kept", st["kept"])
            except Exception as e:  # noqa: BLE001
                short = None
                st["broken"] = True
                _log("detok_suffix: disabled after error %r", e)
        if short is not None:
            try:
                orig_init(self, tokenizer, short)
                st["n"] += 1
                if st["n"] in (1, 100, 1000):
                    _log("detok_suffix: active (request #%d, prompt %d tokens -> %d-token prefill)",
                         st["n"], len(request.prompt_token_ids), len(short.prompt_token_ids))
                return
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("detok_suffix: disabled after error %r", e)
        return orig_init(self, tokenizer, request)

    cls.__init__ = __init__
    _log("patch enabled: AISC_DETOK_SUFFIX (min %d tokens)", n_min)
