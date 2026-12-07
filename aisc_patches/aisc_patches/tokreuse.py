"""AISC_TOK_REUSE: exact prefix-reusing tokenization in the API server.

Requests of one book share ~99.9 % of their prompt text (the book), and tokenizing a 500k-character prompt takes
~0.25 s of CPU on the critical path of every request (before the engine even sees it). The last request of a run
is such a sibling, so this time is part of the run duration that defines QPS.

Byte-level BPE with a regex pre-tokenizer never merges across pre-token boundaries. Right after a newline that is
followed by a non-space character (optionally after one space), there is always a pre-token boundary in the Qwen
pre-tokenizer (newline runs are their own pre-token, or the tail of a punctuation pre-token). So for a new prompt
that shares a long prefix with a recently tokenized prompt:

    ids(new) = ids(old)[:k] + tokenize(new[c:])

where c <= (common prefix - margin) is such a boundary and k is the index of the old token starting at c. The cut is
only used if the old encoding has a token starting exactly at c. Tested exact on all 60 sample prompts and 1500
random cuts (scratchpad tok/prefix_tok.py). AISC_TOK_VERIFY=1 also tokenizes in full and logs any difference
(the full result is used in that mode).

Falls back to the stock path for: short prompts, offset requests, truncation that would apply, tokenizers that add
special tokens, and any error.
"""
import bisect
import collections
import os
import re
import threading
import time

from . import _log, lab_mode


def enable():
    from vllm.renderers.base import BaseRenderer

    orig = BaseRenderer._tokenize_prompt
    MIN_CHARS = int(os.environ.get("AISC_TOK_MIN_CHARS", "20000"))
    MARGIN = 256
    WINDOW = 200000                      # how far back from the divergence point to look for a cut
    VERIFY = os.environ.get("AISC_TOK_VERIFY") == "1"
    SAFE = re.compile(r"\n(?= ?\S)")
    cache = collections.OrderedDict()    # key -> (text, ids, starts)  (most recent last)
    lock = threading.Lock()
    st = {"broken": False, "ok_special": None, "hits": 0, "miss": 0, "saved": 0.0}

    def common_prefix_len(a, b):
        lo, hi = 0, min(len(a), len(b))
        while lo < hi:
            m = (lo + hi + 1) // 2
            if a[:m] == b[:m]:
                lo = m
            else:
                hi = m - 1
        return lo

    def encode(tok, text):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [s for s, _ in enc["offset_mapping"]]

    def remember(text, ids, starts):
        with lock:
            cache[text[:4096]] = (text, ids, starts)    # one entry per prompt beginning (= per book, roughly)
            cache.move_to_end(text[:4096])
            while len(cache) > 24:
                cache.popitem(last=False)

    def reuse(tok, text):
        with lock:
            e = cache.get(text[:4096])
        if e is None:
            return None
        ctext, cids, cstarts = e
        n = common_prefix_len(ctext, text)
        lim = n - MARGIN
        if lim < MIN_CHARS:
            return None
        for m in reversed(list(SAFE.finditer(text, max(0, lim - WINDOW), lim))):
            c = m.end()
            k = bisect.bisect_left(cstarts, c)
            if k < len(cstarts) and cstarts[k] == c:
                sids, sstarts = encode(tok, text[c:])
                return cids[:k] + sids, cstarts[:k] + [s + c for s in sstarts]
        return None

    def _tokenize_prompt(self, prompt, params):
        text = prompt.get("prompt") if isinstance(prompt, dict) else None
        if st["broken"] or not isinstance(text, str) or len(text) < MIN_CHARS or self._wants_offsets(prompt, params):
            return orig(self, prompt, params)
        m = lab_mode()
        if m is not None and "tok" not in m:
            return orig(self, prompt, params)
        try:
            kw = params.get_encode_kwargs()
            tok = self.get_tokenizer()
            if st["ok_special"] is None:     # the shortcut assumes add_special_tokens adds nothing (true for Qwen)
                st["ok_special"] = tok("a b\nc")["input_ids"] == tok("a b\nc", add_special_tokens=False)["input_ids"]
                _log("tok_reuse: tokenizer adds no special tokens: %s", st["ok_special"])
            if not st["ok_special"] and kw.get("add_special_tokens", True):
                return orig(self, prompt, params)
            t0 = time.perf_counter()
            got = reuse(tok, text)
            if got is None:
                ids, starts = encode(tok, text)
                st["miss"] += 1
            else:
                ids, starts = got
                st["hits"] += 1
            t1 = time.perf_counter()
            max_len = kw.get("max_length")
            if kw.get("truncation") and max_len is not None and len(ids) >= max_len:
                return orig(self, prompt, params)        # let the stock path truncate / reject
            if VERIFY:
                full, fstarts = encode(tok, text)
                t2 = time.perf_counter()
                if full != ids:
                    _log("tok_reuse VERIFY MISMATCH (len %d vs %d); using the full result", len(ids), len(full))
                    ids, starts = full, fstarts
                elif got is not None:
                    st["saved"] += (t2 - t1) - (t1 - t0)
                    _log("tok_reuse verify ok: %d tokens, reuse %.1f ms vs full %.1f ms", len(ids), (t1 - t0) * 1e3,
                         (t2 - t1) * 1e3)
            remember(text, ids, starts)
            if st["hits"] + st["miss"] in (1, 2, 10, 100, 1000):
                _log("tok_reuse: %d reused, %d full (last %.1f ms, %d tokens)", st["hits"], st["miss"], (t1 - t0) * 1e3,
                     len(ids))
            return self._build_tokens_prompt(ids, prompt)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("tok_reuse: disabled after error %r; stock tokenization", e)
            return orig(self, prompt, params)

    BaseRenderer._tokenize_prompt = _tokenize_prompt
