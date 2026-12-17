"""AISC_RECHECK=<margin>: a second look with the full prompt when the answer from the selected prompt is a near tie.

AISC_PRUNE answers a request whose task quotes the document from a small selection of the prompt. On a few percent
of such requests the first generated token is close to a tie between two candidates, and those are the requests
whose answer depends on what was selected (lab, 688 next-sentence questions: the three answers that fell below
60 % of a full-prompt run had a top-1 / top-2 probability gap of 0.06 - 0.12, and 4 % of all questions have a gap
below 0.3). The rule, the same for every request: generate from the selected prompt; if the probability gap of the
first generated token is below the margin, generate the response from the complete original prompt instead and
send that. What is sent is always one unmodified generation of the model with the client's own parameters.

Only requests that the selection treated as "pointed" are looked at (prune.py hands over a way to tokenize the
original prompt). The first pass asks the sampler for the two most likely tokens; the client gets log-probabilities
only if it asked for them. The first pass is not aborted when a second look starts: it finishes on its own and its
output is dropped. AISC_RECHECK_SHARE (0.10) bounds the share of requests that may take the second look, so that an
unexpected kind of task cannot turn every request into a full-prompt one.
"""
import asyncio
import math
import os
import threading

_STASH = {}                      # signature of the selected prompt's tokens -> function that tokenizes the original
_LOCK = threading.Lock()
_CFG = {"tau": float(os.environ.get("AISC_RECHECK", "0") or 0)}
_TASKS = set()


def active():
    return _CFG["tau"] > 0


def _sig(ids):
    return (len(ids), hash(tuple(ids[:32])), hash(tuple(ids[-256:])))


def remember(tok_prompt, full_fn):
    """Called by prune.py for a pointed request: tok_prompt is the tokenized selection."""
    ids = tok_prompt.get("prompt_token_ids")
    if ids is None:
        return
    with _LOCK:
        if len(_STASH) >= 512:                           # requests that never reached generate()
            for k in list(_STASH)[:256]:
                del _STASH[k]
        _STASH[_sig(ids)] = full_fn


def _gap(out):
    """Probability gap between the two most likely candidates of the first generated token; None if unknown."""
    lp = out.outputs[0].logprobs if out.outputs else None
    if not lp:
        return None
    ps = sorted((math.exp(v.logprob) for v in lp[0].values()), reverse=True)
    if len(ps) < 2:
        return None
    return ps[0] - ps[1]


async def _drain(agen):
    try:
        async for _ in agen:
            pass
    except BaseException:  # noqa: BLE001  the first pass is of no interest any more
        pass


def enable(log):
    from vllm.v1.engine.async_llm import AsyncLLM

    tau = _CFG["tau"]
    share = float(os.environ.get("AISC_RECHECK_SHARE", "0.10"))
    edf_s = float(os.environ.get("AISC_RECHECK_EDF_S", "1"))
    orig = AsyncLLM.generate
    st = {"seen": 0, "again": 0, "broken": False, "skipped": 0}

    def _strip(out):
        for o in out.outputs:
            o.logprobs = None
        return out

    async def generate(self, prompt, sampling_params, request_id, **kw):
        fn = None
        try:
            if not st["broken"] and isinstance(prompt, dict) and getattr(sampling_params, "n", 1) == 1:
                ids = prompt.get("prompt_token_ids")
                if ids is not None:
                    with _LOCK:
                        fn = _STASH.pop(_sig(ids), None)
        except Exception:  # noqa: BLE001
            fn = None
        sp1, want = sampling_params, None
        if fn is not None:
            try:
                want = sampling_params.logprobs
                if not want or want < 2:
                    sp1 = sampling_params.clone()
                    sp1.logprobs = 2
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                log("recheck: disabled after error %r; requests are served from the selection only", e)
                fn, sp1 = None, sampling_params
        if fn is None:
            async for out in orig(self, prompt, sampling_params, request_id, **kw):
                yield out
            return

        st["seen"] += 1
        strip = not want
        agen = orig(self, prompt, sp1, request_id, **kw)
        held, gap = [], None
        async for out in agen:                           # up to the first output that carries a token
            held.append(out)
            try:
                gap = _gap(out)
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                log("recheck: disabled after error %r; requests are served from the selection only", e)
                gap = None
                break
            if gap is not None or out.finished:
                break

        again = None
        if gap is not None and gap < tau and not st["broken"]:
            if st["again"] >= 2 + share * st["seen"]:
                st["skipped"] += 1
                log("recheck: gap %.3f but the share is used up (%d of %d requests), selection kept", gap,
                    st["again"], st["seen"])
            else:
                try:
                    tp = await asyncio.get_running_loop().run_in_executor(None, fn)
                    ids2 = list(tp["prompt_token_ids"])
                    room = self.model_config.max_model_len - len(ids2)
                    if room < 1:
                        raise ValueError("the original prompt leaves no room for output")
                    sp2 = sampling_params.clone()
                    if sp2.max_tokens is None or sp2.max_tokens > room:
                        sp2.max_tokens = room
                    # The limit of this request is that of the complete prompt counted from the first arrival;
                    # the scheduler's default (S x solo of what it is given) would be past it (edf.py).
                    ea = dict(sp2.extra_args or {})
                    ea["aisc_edf_s"] = edf_s
                    sp2.extra_args = ea
                    p2 = dict(prompt)
                    p2["prompt_token_ids"] = ids2
                    if tp.get("prompt") is not None:
                        p2["prompt"] = tp["prompt"]
                    # Its own cache key: the first block is shared with the selection, and a request with a
                    # host-store hit waits in the KV-load queue until the whole prompt fits beside everything
                    # running, behind every smaller request that arrives meanwhile (1116 s for 145k tokens at
                    # 1.8 x the evaluation load). Without a hit it is an ordinary request in arrival order.
                    p2["cache_salt"] = "aisc-recheck-%s" % request_id
                    again = (p2, sp2)
                except Exception as e:  # noqa: BLE001
                    log("recheck: second look not possible (%r), selection kept", e)

        if again is None:
            for out in held:
                yield _strip(out) if strip else out
            async for out in agen:
                yield _strip(out) if strip else out
            return

        st["again"] += 1
        log("recheck: #%d of %d pointed requests, first-token gap %.3f < %.2f: %d -> %d prompt tokens", st["again"],
            st["seen"], gap, tau, len(prompt["prompt_token_ids"]), len(again[0]["prompt_token_ids"]))
        if not (held and held[-1].finished):
            t = asyncio.ensure_future(_drain(agen))      # the first pass ends on its own
            _TASKS.add(t)
            t.add_done_callback(_TASKS.discard)
        async for out in orig(self, again[0], again[1], request_id + "-r", **kw):
            yield out

    AsyncLLM.generate = generate
    log("patch enabled: AISC_RECHECK (first-token gap below %.2f -> the response is generated from the complete "
        "prompt; at most 2 + %.0f %% of the pointed requests)", tau, 100 * share)
