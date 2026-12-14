"""vLLM general plugin: runtime patches, each enabled by an env var.

AISC_EMBED_UVA=1  Keep the Qwen3.5 input embedding table (248320x4096 BF16, ~1.9 GiB) in pinned host
                  memory and let the embedding lookup read it via a UVA device view (zero-copy). This is
                  the same mechanism as vLLM's `--cpu-offload-gb` (UVAOffloader), applied to the
                  embedding only. Weights stay BF16; numerics are unchanged (a row gather).
AISC_FORCE_PSI=1  Make `--prefill-schedule-interval N` work under backlog: vLLM 0.34 disables the interval once a
                  release step cannot drain the waiting queue (prefill_capacity_bound), which is exactly the
                  overloaded case where decodes need protecting. We clear that flag before every schedule().
AISC_SJF=1        Gated urgency admission inside the cache-aware admission window. Default vLLM order there:
                  requests with a cached prefix first (deepest first), cold requests in arrival order.
                  When at least AISC_SJF_BOOKS (default 3) *different cold books* are waiting (a real
                  backlog; a book = requests sharing the same early prompt tokens), the cold books are
                  admitted most-urgent first: urgency = waiting time of the book's oldest request / its
                  cold tokens. The per-request TTFT SLO is a ratio to the solo TTFT, which is proportional
                  to the tokens that must be prefilled, so this serves the book nearest its limit first
                  (shortest-job-first with built-in aging: a long book's urgency grows while it waits).
                  Requests of one book keep their arrival order. Below the gate nothing changes.
                  Measured (ungated): S4 worst TTFT ratio 22.8x -> 13.6x, 2x load 10.0x -> 9.0x, but a
                  loss at 1x load, hence the gate. The gate is hardware independent (no timing estimate).
AISC_DECODE_CAP=N While any running request is decoding, cap the tokens scheduled per step to N
                  (prefill chunks get smaller), so decode steps are not stretched by long prefill
                  chunks (TPOT SLO). With no decodes running, the full max-num-batched-tokens is used.
"""
import os
import sys


def _log(msg, *args):
    # vLLM reconfigures logging in worker processes; print to stderr so messages always show up.
    print("[aisc] " + (msg % args if args else msg), file=sys.stderr, flush=True)

_done = False
_mode = {"t": 0.0, "v": None}


def lab_mode():
    """Development only: AISC_LAB_MODE_FILE names a file whose words switch patches on/off at run time
    (re-read at most twice a second). Returns None when the variable is unset (= patches always on)."""
    path = os.environ.get("AISC_LAB_MODE_FILE")
    if not path:
        return None
    import time
    now = time.monotonic()
    if now - _mode["t"] > 0.5:
        _mode["t"] = now
        try:
            with open(path) as f:
                _mode["v"] = set(f.read().split())
        except OSError:
            _mode["v"] = set()
    return _mode["v"]


def _embed_uva():
    import torch
    from vllm.model_executor.model_loader import base_loader
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # Hook after the whole model is loaded (robust to how sub-modules load their weights).
    orig_load_model = base_loader.BaseModelLoader.load_model

    def load_model(self, *args, **kwargs):
        model = orig_load_model(self, *args, **kwargs)
        for name, mod in model.named_modules():
            if not name.endswith("embed_tokens"):
                continue
            p = getattr(mod, "weight", None)
            if p is None or p.device.type != "cuda":
                _log("%s not on cuda (%s); UVA skipped", name, None if p is None else p.device)
                continue
            cpu = torch.empty(p.shape, dtype=p.dtype, device="cpu").pin_memory()
            cpu.copy_(p.data)
            p.data = get_accelerator_view_from_cpu_tensor(cpu)
            p._vllm_is_uva_offloaded = True
            _log("%s %s moved to pinned host memory (UVA view), %.2f GiB", name, tuple(p.shape),
                 cpu.numel() * cpu.element_size() / 2**30)
        torch.cuda.empty_cache()
        return model

    base_loader.BaseModelLoader.load_model = load_model


def _decode_cap(cap):
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        full = self.max_num_scheduled_tokens
        n_dec = sum(1 for r in self.running if r.num_output_tokens > 0)
        if n_dec:
            self.max_num_scheduled_tokens = min(full, cap + n_dec)
        try:
            return orig_schedule(self, *args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = full

    Scheduler.schedule = schedule


def _sjf():
    import itertools
    import time

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    min_books = int(os.environ.get("AISC_SJF_BOOKS", "3"))
    orig_reorder = Scheduler._reorder_waiting_by_cached_prefix
    state = {"on": False, "n_on": 0}

    def book_of(r):
        b = getattr(r, "_aisc_book", None)
        if b is None:
            ids = r.prompt_token_ids
            if ids is not None and r.num_prompt_tokens >= 2112:
                b = hash(tuple(int(x) for x in ids[2048:2112]))  # inside the book text, past any preamble
            else:
                b = id(r)
            r._aisc_book = b
        return b

    def reorder(self):
        if len(self.waiting) < 2:
            return
        if self.kv_cache_manager.usage < self.cache_aware_threshold:
            return
        head = list(itertools.islice(self.waiting, self.cache_aware_window))
        slots = [i for i, r in enumerate(head)
                 if r.status == RequestStatus.WAITING and not r.num_computed_tokens]
        if len(slots) < 2:
            return
        get_num_cached = self.kv_cache_manager.get_num_cached_tokens
        cached = {i: get_num_cached(head[i]) for i in slots}
        now = time.time()
        urgency = {}  # cold book -> urgency of its oldest waiting request
        for i in slots:
            if cached[i]:
                continue
            r = head[i]
            u = max(0.0, now - r.arrival_time) / max(1, r.num_prompt_tokens)
            b = book_of(r)
            if u > urgency.get(b, -1.0):
                urgency[b] = u
        on = len(urgency) >= min_books
        if on != state["on"]:
            state["on"] = on
            if on:
                state["n_on"] += 1
                if state["n_on"] <= 20 or state["n_on"] % 50 == 0:
                    _log("sjf: urgency order ON (%d cold books waiting, activation #%d)", len(urgency), state["n_on"])
        if not on:
            return orig_reorder(self)

        def key(i):
            if cached[i]:
                return (0, -cached[i], 0.0, i)  # cached prefix first, deepest first (as upstream)
            return (1, 0, -urgency[book_of(head[i])], i)  # then cold books by urgency, arrival order inside

        order = sorted(slots, key=key)
        if order == slots:
            return
        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        self.waiting.remove_requests(head)
        for r in reversed(reordered):
            self.waiting.prepend_request(r)

    def safe_reorder(self):
        # Never let this optional policy take the engine down: on any error fall back to upstream for good.
        if state.get("broken"):
            return orig_reorder(self)
        try:
            return reorder(self)
        except Exception as e:  # noqa: BLE001
            state["broken"] = True
            _log("sjf: disabled after error %r; using upstream order", e)
            return orig_reorder(self)

    Scheduler._reorder_waiting_by_cached_prefix = safe_reorder


def _force_psi():
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        self.prefill_capacity_bound = False
        return orig_schedule(self, *args, **kwargs)

    Scheduler.schedule = schedule


def register():
    global _done
    if _done:
        return
    _done = True
    if os.environ.get("AISC_EMBED_UVA") == "1":
        _embed_uva()
        _log("patch enabled: AISC_EMBED_UVA")
    if os.environ.get("AISC_FORCE_PSI") == "1":
        _force_psi()
        _log("patch enabled: AISC_FORCE_PSI")
    if os.environ.get("AISC_TPOT_GUARD") == "1":  # scheduling only: hold prefill while a decoding request's TPOT has no room
        from . import tpotguard
        tpotguard.enable(_log)
    if os.environ.get("AISC_SJF") == "1" and os.environ.get("AISC_EDF") == "1":  # experimental: deadline order
        from . import edf
        edf.enable(_log)
        _log("patch enabled: AISC_SJF + AISC_EDF (min cold books=%s, S=%s)", os.environ.get("AISC_SJF_BOOKS", "3"),
             os.environ.get("AISC_EDF_S", "12"))
    elif os.environ.get("AISC_SJF") == "1":
        _sjf()
        _log("patch enabled: AISC_SJF (min cold books=%s)", os.environ.get("AISC_SJF_BOOKS", "3"))
    if os.environ.get("AISC_FINE_HITS") == "1":  # experimental: siblings resume at the shared-prefix junction
        from . import finehits
        finehits.enable(_log)
        _log("patch enabled: AISC_FINE_HITS (span %s, min junction gain %s)", os.environ.get("AISC_FINE_SPAN", "1088"),
             os.environ.get("AISC_FINE_MIN_GAIN", "128"))
    if os.environ.get("AISC_PRE_CKPT") == "1":  # scheduling only: one more reusable state checkpoint, one block below the last
        from . import preckpt
        preckpt.enable(_log)
        _log("patch enabled: AISC_PRE_CKPT (extra recurrent-state checkpoint one block below the last block boundary)")
    if os.environ.get("AISC_DETOK_SUFFIX") == "1":  # exact: prime the streaming detokenizer with the prompt tail only
        from . import detokprime
        detokprime.enable(_log)
    if os.environ.get("AISC_TOK_REUSE") == "1":
        from . import tokreuse
        tokreuse.enable()
        _log("patch enabled: AISC_TOK_REUSE")
    if os.environ.get("AISC_ATTN_I8") == "1":  # experimental, not shipped; before attn_seg so that one wraps it
        from . import attn_i8
        attn_i8.enable()
        _log("patch enabled: AISC_ATTN_I8 (experimental; margin %s)", os.environ.get("AISC_I8_MARGIN", "4096"))
    if os.environ.get("AISC_ATTN_BF16") == "1":
        from . import attn_seg
        attn_seg.enable()
        _log("patch enabled: AISC_ATTN_BF16 (segment %s tokens)", os.environ.get("AISC_ATTN_SEG", "32768"))
    if os.environ.get("AISC_DCE") == "1":  # after attn_seg: wraps whatever prefill wrapper that one installed
        from . import dce
        dce.enable()
        _log("patch enabled: AISC_DCE (last-layer margin %s)", os.environ.get("AISC_DCE_L31", "0"))
    if os.environ.get("AISC_FILL") is not None and os.environ.get("AISC_DCE") == "1":  # experimental, not shipped
        from . import latefill
        latefill.enable()
        _log("patch enabled: AISC_FILL (experimental late-layer fill; S=%s)", os.environ.get("AISC_FILL"))
    if os.environ.get("AISC_DCE_MTP_TAIL") == "1":  # experimental (exact): skip the MTP head's dead tail on draft-less prefill
        from . import mtptail
        mtptail.enable()
        _log("patch enabled: AISC_DCE_MTP_TAIL (experimental)")
    if os.environ.get("AISC_SOFT_ADMIT") == "1":  # experimental, not shipped
        from . import softadmit
        softadmit.enable()
        _log("patch enabled: AISC_SOFT_ADMIT (experimental; headroom %s blocks)", os.environ.get("AISC_SOFT_HEADROOM", "16"))
    if os.environ.get("AISC_STEP_PROF") == "1":  # development only
        from . import lab
        lab.step_prof()
    if os.environ.get("AISC_LATEFILL") is not None:  # development only (quality emulation)
        from . import lab
        lab.latefill()
    if os.environ.get("AISC_SCHED_PROF") == "1":  # development only
        from . import lab
        lab.sched_prof()
    if os.environ.get("AISC_SIB_TRACE") == "1":  # development only
        from . import lab
        lab.sib_trace()
    if os.environ.get("AISC_LAYER_PROF") == "1":  # development only
        from . import lab
        lab.layer_prof()
    if os.environ.get("AISC_ATTN_DUMP"):  # development only (see lab.py)
        from . import lab
        lab.attn_dump(os.environ["AISC_ATTN_DUMP"])
    cap = int(os.environ.get("AISC_DECODE_CAP", "0"))
    if cap > 0:
        _decode_cap(cap)
        _log("patch enabled: AISC_DECODE_CAP=%d", cap)
