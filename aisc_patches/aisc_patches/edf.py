"""AISC_EDF=1 (with AISC_SJF=1): deadline-ordered admission of cold books.

Replaces the urgency rule of AISC_SJF (waiting time / tokens, most stretched first) inside the same gate.

Why: the TTFT limit is a ratio to the solo TTFT of *that* prompt, so every request has a deadline
    arrival + 10 x solo(prompt length)
and a short book's deadline is minutes away while a long book's is far (solo time grows faster than
linearly, attention is quadratic). "Most stretched first" looks only at the past: it picks a long book that
has waited long, and running it costs every short book behind it several times its own solo time. Earliest
deadline first looks at what each book can still afford. On the full-dataset run (86 books, 516 requests)
the old rule left 5 books above 10 x after a cluster of long books; a book-level replay of the same arrivals
with deadline order gives 0 above 10 x (max 12.6 x -> 9.2 x), flat for a deadline scale of 1 x .. 2 x.

Deadline of a waiting cold request:  arrival + S * scale * units(prompt tokens)
    units(n) = k + BETA * k^2, k = n / 1000   (shape of the solo TTFT: 0.283 k + 0.00334 k^2 s on the 3090)
    scale    = seconds per unit, measured on this server: median over the last cold prefills of
               (time from admission to prefill complete) / (units still to compute at admission).
               Until the first measurement: AISC_EDF_PRIOR (default 0.2).
    S        = AISC_EDF_S (default 12; the baseline's solo run is slower than ours, and the replay is flat
               from 10 to 20)
A cold book's deadline is that of its oldest waiting request; requests of one book keep arrival order.

AISC_EDF_CAP=<seconds> (default 0 = off; not in v0.8.0): no deadline later than the moment the request must
start for its first token to leave within <seconds> of arrival, i.e. min(deadline, arrival + cap - scale *
units). The official client gives up after 3600 s without counting the request as merely late; under a load
the server cannot carry, plain deadline order holds the longest book for S x its solo time (3860 s for 248k
tokens at the measured 0.33 s per unit) while later, shorter books are served (`c8_all86_k2.2`: 6 timeouts).

Scope: the gate and the order look at the first AISC_EDF_SCAN (default 96) waiting requests instead of the
16-request cache-aware window, because in a deep backlog a short book arrives far behind that window. Cached
prefixes are still only looked up for the window (deepest first, as upstream); beyond it only requests of
cold books are moved. Below the gate (fewer than AISC_SJF_BOOKS cold books waiting) nothing changes.
"""
import itertools
import os
import statistics
import time

BETA = 0.0118


def units(n):
    k = n / 1000.0
    return k + BETA * k * k


def enable(_log):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    min_books = int(os.environ.get("AISC_SJF_BOOKS", "3"))
    S = float(os.environ.get("AISC_EDF_S", "12"))
    prior = float(os.environ.get("AISC_EDF_PRIOR", "0.2"))
    scan = int(os.environ.get("AISC_EDF_SCAN", "96"))
    cap = float(os.environ.get("AISC_EDF_CAP", "0"))
    debug = os.environ.get("AISC_EDF_DEBUG") == "1"
    orig_reorder = Scheduler._reorder_waiting_by_cached_prefix
    state = {"on": False, "n_on": 0, "samples": [], "scale": prior, "n_s": 0, "n_moves": 0}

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

    def observe(self, now):
        """Measure seconds per unit on cold prefills that complete (admission -> last prompt token scheduled)."""
        for r in self.running:
            st = getattr(r, "_aisc_pf", None)
            done = r.num_computed_tokens >= r.num_prompt_tokens
            if st is None:
                r._aisc_pf = st = [now, r.num_computed_tokens, done]
                continue
            if st[2]:
                continue
            if r.num_computed_tokens < st[1]:  # restarted (preempted): measure again from here
                st[0], st[1] = now, r.num_computed_tokens
                continue
            if done:
                st[2] = True
                if r.num_prompt_tokens - st[1] >= 20000 and now > st[0]:
                    s = (now - st[0]) / (units(r.num_prompt_tokens) - units(st[1]))
                    sm = state["samples"]
                    sm.append(s)
                    del sm[:-5]
                    state["scale"] = statistics.median(sm)
                    state["n_s"] += 1
                    if state["n_s"] <= 5 or state["n_s"] % 25 == 0:
                        _log("edf: prefill sample #%d %.3f s/unit (%d tokens) -> scale %.3f",
                             state["n_s"], s, r.num_prompt_tokens, state["scale"])

    def reorder(self):
        now = time.time()
        observe(self, now)
        if len(self.waiting) < 2:
            return
        if self.kv_cache_manager.usage < self.cache_aware_threshold:
            return
        window = self.cache_aware_window
        head = list(itertools.islice(self.waiting, max(scan, window)))
        plain = [i for i, r in enumerate(head)
                 if r.status == RequestStatus.WAITING and not r.num_computed_tokens]
        if len(plain) < 2:
            return
        get_num_cached = self.kv_cache_manager.get_num_cached_tokens
        cached = {}
        book_cold = {}  # for requests beyond the window: is their book cold (one lookup per book)
        slots = []
        for i in plain:
            r = head[i]
            if i < window:
                cached[i] = get_num_cached(r)
                slots.append(i)
            else:
                b = book_of(r)
                c = book_cold.get(b)
                if c is None:
                    c = book_cold[b] = not get_num_cached(r)
                if c:
                    cached[i] = 0
                    slots.append(i)
        scale = S * state["scale"]
        deadline = {}  # cold book -> deadline of its oldest waiting request
        for i in slots:
            if cached[i]:
                continue
            r = head[i]
            u = units(r.num_prompt_tokens)
            d = scale * u
            if cap > 0:
                d = min(d, max(cap - state["scale"] * u, 0.0))
            d += r.arrival_time
            b = book_of(r)
            if d < deadline.get(b, float("inf")):
                deadline[b] = d
        on = len(deadline) >= min_books
        if on != state["on"]:
            state["on"] = on
            if on:
                state["n_on"] += 1
                if state["n_on"] <= 20 or state["n_on"] % 50 == 0:
                    _log("edf: deadline order ON (%d cold books waiting, activation #%d, scale %.3f s/unit)",
                         len(deadline), state["n_on"], state["scale"])
        if not on:
            return orig_reorder(self)

        def key(i):
            if cached[i]:
                return (0, -cached[i], 0.0, i)  # cached prefix first, deepest first (as upstream)
            return (1, 0, deadline[book_of(head[i])], i)  # then cold books by deadline, arrival order inside

        order = sorted(slots, key=key)
        if order == slots:
            return
        last = max(slots) + 1  # nothing beyond the last moved slot needs touching
        head = head[:last]
        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        self.waiting.remove_requests(head)
        for r in reversed(reordered):
            self.waiting.prepend_request(r)
        state["n_moves"] += 1
        if debug and (state["n_moves"] <= 40 or state["n_moves"] % 50 == 0):
            first = reordered[slots[0]]
            _log("edf: move #%d: %d slots, %d cold books; head now %d tokens, waited %.0f s, slack %.0f s",
                 state["n_moves"], len(slots), len(deadline), first.num_prompt_tokens,
                 now - first.arrival_time,
                 first.arrival_time + scale * units(first.num_prompt_tokens) - now)

    def safe_reorder(self):
        # Never let this optional policy take the engine down: on any error fall back to upstream for good.
        if state.get("broken"):
            return orig_reorder(self)
        try:
            return reorder(self)
        except Exception as e:  # noqa: BLE001
            state["broken"] = True
            _log("edf: disabled after error %r; using upstream order", e)
            return orig_reorder(self)

    Scheduler._reorder_waiting_by_cached_prefix = safe_reorder
