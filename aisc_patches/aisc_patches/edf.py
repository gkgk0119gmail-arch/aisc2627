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

AISC_HOST_WARM=1 (off in every image up to cand11): a waiting request whose book is no longer in the GPU
cache but was prefilled completely before (so its blocks are in the host store) is a sub-second job (a host
load plus the question), yet for every rule above it is a cold book with a book-sized cost. With the switch
on such a request goes right after the GPU-cached ones, in arrival order, if
  (a) its whole book fits into the blocks that are free now beside the reservations of the prefills in flight
      (the rule upstream applies to a host load). One that does not fit stays a cold book for the order: a
      request that cannot be admitted stops the admission loop, so putting it first would hold back a cold
      book that does fit; and
  (b) it does not hold back the next cold book for long. If that book still fits beside it, nothing is
      lost. Otherwise it goes ahead only while
        - the cold book could not start now anyway (it does not fit, or a cold prefill is in flight: prefills
          run one at a time), and
        - the cold book has been kept waiting at the head with the prefill pipeline idle for less than its
          allowance, AISC_HOST_WARM_HOLD (default 0.25) x its own solo prefill time, at least 5 s, and
        - no request that stays in the cold order is past its deadline (which includes the AISC_EDF_CAP start
          time). Once one is, the load is more than the server can carry inside the limits, the remaining
          job is to keep every request clear of the client's 3600 s, and the deadline order with the cap is
          the tested protection for that: nothing jumps the line any more.
      History: with (a) alone a steady stream of such requests keeps the pool occupied and a long cold book
      at the head never finds room (`shuf40_bighw_k2`: a 204k-token book waited 3157 s; the three longest
      books spent 109, 232 and 72 s at the head). A strict version (go ahead only if the cold book fits
      beside it or a long cold prefill is in flight) gave the whole gain back (`shuf40_c12_k2`: revisit
      median 564 s against 54 s), because the head cold book is waiting for room most of the time (3614 s of
      a 4343 s run) and that is exactly when a host copy can use the free blocks.
      With the allowance but without the "nobody is late" condition (`shuf40_c12c_k2`, `shuf40_c12d_k2`) the
      revisit median was 302 / 256 s, but the request at the end of the deadline order (a revisit of the
      234k-token book, too large to ever fit beside anything) waited 3227 / 3191 s against 2793 s without
      the switch: every host copy that goes ahead is paid for by the end of the line.
This applies below the gate as well. Which books the host store holds is tracked here (most recently completed last, up to
AISC_HOST_WARM_TOKENS prompt tokens, default 90 % of the store size at 20.05 MB per 1088-token block); a
wrong guess only costs that request its place in the order.
"""
import collections
import itertools
import os
import statistics
import time

BETA = 0.0118


def units(n):
    k = n / 1000.0
    return k + BETA * k * k


# With windowed prefill attention (AISC_ATTN_WIN, attn_seg.py) our own prefill no longer follows the quadratic
# shape, while the limit still does (10 x the baseline's dense solo run). The deadline keeps units(); the scale is
# measured, and our own prefill time is estimated, with the cost we actually pay:
_WIN_K = (int(os.environ.get("AISC_ATTN_WIN", "0") or 0) + int(os.environ.get("AISC_ATTN_WIN_HEAD", "1024")) + 1088) / 1000.0
_WIN_ON = int(os.environ.get("AISC_ATTN_WIN", "0") or 0) > 0


def units_act(n):
    k = n / 1000.0
    if not _WIN_ON or k <= _WIN_K:
        return k + BETA * k * k
    return k + BETA * (2.0 * _WIN_K * k - _WIN_K * _WIN_K)


def enable(_log):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    min_books = int(os.environ.get("AISC_SJF_BOOKS", "3"))
    S = float(os.environ.get("AISC_EDF_S", "12"))
    prior = float(os.environ.get("AISC_EDF_PRIOR", "0.2"))
    scan = int(os.environ.get("AISC_EDF_SCAN", "96"))
    cap = float(os.environ.get("AISC_EDF_CAP", "0"))
    debug = os.environ.get("AISC_EDF_DEBUG") == "1"
    warm_on = os.environ.get("AISC_HOST_WARM") == "1"
    try:
        store_gib = float(os.environ.get("KV_OFFLOAD_GIB") or 64)
    except ValueError:
        store_gib = 64.0
    warm_cap = int(os.environ.get("AISC_HOST_WARM_TOKENS") or store_gib * 2 ** 30 / 20054016 * 1088 * 0.9)
    warm = collections.OrderedDict()  # book -> prompt tokens of its longest completed request, oldest first
    hold_frac = float(os.environ.get("AISC_HOST_WARM_HOLD", "0.25"))
    held = {}  # request id -> [seconds it was the next cold book without room and without a prefill running, last seen]
    orig_reorder = Scheduler._reorder_waiting_by_cached_prefix
    state = {"on": False, "n_on": 0, "samples": [], "scale": prior, "n_s": 0, "n_moves": 0,
             "warm_sum": 0, "n_warm": 0, "n_stop": 0}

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

    def s_of(r):
        # Deadline factor of this request: S, or the one the request carries (recheck.py: a second look at a
        # complete prompt has the limit of that prompt from the first arrival, far inside S x its solo time).
        v = getattr(r, "_aisc_s", None)
        if v is None:
            v = S
            try:
                ea = r.sampling_params.extra_args
                if ea and "aisc_edf_s" in ea:
                    v = min(S, max(0.5, float(ea["aisc_edf_s"])))
            except Exception:  # noqa: BLE001
                v = S
            r._aisc_s = v
        return v

    def mark_warm(r):
        n = r.num_prompt_tokens
        if n < 20000:
            return
        b = book_of(r)
        old = warm.pop(b, 0)
        warm[b] = max(old, n)
        state["warm_sum"] += warm[b] - old
        while state["warm_sum"] > warm_cap and len(warm) > 1:
            _, m = warm.popitem(last=False)
            state["warm_sum"] -= m

    def observe(self, now):
        """Measure seconds per unit on cold prefills that complete (admission -> last prompt token scheduled)."""
        for r in self.running:
            st = getattr(r, "_aisc_pf", None)
            done = r.num_computed_tokens >= r.num_prompt_tokens
            if warm_on and done and not getattr(r, "_aisc_warm", False):
                r._aisc_warm = True
                mark_warm(r)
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
                    s = (now - st[0]) / (units_act(r.num_prompt_tokens) - units_act(st[1]))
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
        dl_req = {}  # slot -> deadline of that request
        for i in slots:
            if cached[i]:
                continue
            r = head[i]
            u = units(r.num_prompt_tokens)
            d = s_of(r) * state["scale"] * u
            if cap > 0:
                d = min(d, max(cap - state["scale"] * units_act(r.num_prompt_tokens), 0.0))
            d += r.arrival_time
            dl_req[i] = d
            b = book_of(r)
            if d < deadline.get(b, float("inf")):
                deadline[b] = d
        warm_slots = set()  # slots whose book is in the host store and may go ahead of the cold books now
        if warm_on and warm:
            bs = self.cache_config.block_size
            cand = [i for i in slots if not cached[i] and head[i].num_prompt_tokens >= 20000
                    and book_of(head[i]) in warm]
            if cand:
                try:
                    reserved = self._inflight_prefill_reserved_blocks()
                    avail = (self.kv_cache_manager.block_pool.get_num_free_blocks() - reserved
                             - self._spec_decode_step_blocks)
                except Exception:  # noqa: BLE001
                    reserved, avail = 0, -1
                need = {i: (head[i].num_prompt_tokens + bs - 1) // bs + 9 for i in cand}
                cand = [i for i in cand if need[i] <= avail]
                # the next cold book: first of the remaining requests in the order they would get below
                cset = set(cand)
                rest = [i for i in slots if not cached[i] and i not in cset]
                need_next = 0
                stop = False  # the next cold book may not be held back (any longer)
                if rest:
                    gate = len({book_of(head[i]) for i in rest}) >= min_books
                    nxt = min(rest, key=lambda i: (deadline[book_of(head[i])] if gate else 0.0, i))
                    r = head[nxt]
                    need_next = (r.num_prompt_tokens + bs - 1) // bs + 9
                    rid = getattr(r, "request_id", None) or id(r)
                    e = held.get(rid)
                    if need_next > avail and reserved < 8:  # waiting for room, nothing being prefilled
                        if e is None:
                            if len(held) > 512:
                                for k in [k for k, v in held.items() if v[1] < now - 600]:
                                    del held[k]
                            e = held[rid] = [0.0, now]
                        e[0] += min(now - e[1], 2.0)
                        e[1] = now
                    elif e is not None:
                        e[1] = now
                    solo = state["scale"] * units_act(r.num_prompt_tokens)
                    stop = ((e is not None and e[0] >= max(5.0, hold_frac * solo))
                            or any(dl_req[i] <= now for i in rest))
                    if stop and cand:
                        state["n_stop"] += 1
                        if state["n_stop"] in (1, 2, 5, 20, 100, 500, 2000, 10000):
                            _log("edf: host-warm stop #%d: cold book of %d tokens (waited %.0f s, held %.0f s) goes "
                                 "first, %d host copies stay behind it", state["n_stop"], r.num_prompt_tokens,
                                 now - r.arrival_time, e[0] if e else 0.0, len(cand))
                for i in sorted(cand, key=lambda i: (head[i].arrival_time, i)):
                    if need[i] > avail:
                        continue
                    if need_next and avail - need[i] < need_next:  # it takes room the next cold book needs
                        if stop or (need_next <= avail and reserved < 8):  # held long enough / could start now
                            continue
                    warm_slots.add(i)
                    avail -= need[i]
            moved = {book_of(head[i]) for i in warm_slots}
            left = {book_of(head[i]) for i in slots if not cached[i] and i not in warm_slots}
            for b in moved - left:  # a book all of whose requests go ahead does not count as cold for the gate
                deadline.pop(b, None)
        on = len(deadline) >= min_books
        if on != state["on"]:
            state["on"] = on
            if on:
                state["n_on"] += 1
                if state["n_on"] <= 20 or state["n_on"] % 50 == 0:
                    _log("edf: deadline order ON (%d cold books waiting, activation #%d, scale %.3f s/unit)",
                         len(deadline), state["n_on"], state["scale"])
        # Second looks (recheck.py): a complete prompt is by far the longest job here and its limit is far away in
        # seconds, while a request behind it may have a limit of a minute or two. Until its own deadline it stays
        # behind everything else that waits; from then on it goes ahead of the cold books.
        sl_slots = {i for i in slots if not cached[i] and s_of(head[i]) < S}
        if not on and not warm_slots and not sl_slots:
            return orig_reorder(self)

        def key(i):
            if cached[i]:
                return (0, -cached[i], 0.0, i)  # cached prefix first, deepest first (as upstream)
            if i in warm_slots:
                return (1, 0, head[i].arrival_time, i)  # then books with a host copy that fit now
            if i in sl_slots:
                return (2, 0, dl_req[i], i) if dl_req[i] <= now else (4, 0, 0.0, i)
            # then cold books: by deadline above the gate, in arrival order below it
            return (3, 0, deadline[book_of(head[i])] if on else 0.0, i)

        order = sorted(slots, key=key)
        if debug and now - state.get("t_snap", 0.0) >= 20.0:
            try:
                # development: the queue as this call leaves it. Per request: prompt kilotokens, class (c cached,
                # h host copy going ahead, d cold, - not touched), cached kilotokens, seconds waited, seconds to deadline
                state["t_snap"] = now
                sset = set(slots)
                new_at = dict(zip(slots, order))
                out = []
                for pos in range(min(len(head), 28)):
                    src = new_at.get(pos, pos)
                    r = head[src]
                    if src not in sset:
                        try:
                            c = get_num_cached(r) if r.status == RequestStatus.WAITING else -1
                        except Exception:  # noqa: BLE001
                            c = -2
                        out.append("%dk/-/%s/%d/%d" % (r.num_prompt_tokens // 1000, c // 1000 if c >= 0 else c,
                                                        r.num_computed_tokens // 1000, now - r.arrival_time))
                        continue
                    cl = "c" if cached[src] else ("h" if src in warm_slots else "d")
                    dl = deadline.get(book_of(r))
                    out.append("%dk/%s/%d/%d/%s%s" % (r.num_prompt_tokens // 1000, cl, cached[src] // 1000,
                                                       now - r.arrival_time, "%d" % (dl - now) if dl is not None else "x",
                                                       "w" if book_of(r) in warm else ""))
                old = []  # where the requests that have waited longest stand (position:kilotokens:class:cached)
                for pos in range(len(head)):
                    src = new_at.get(pos, pos)
                    r = head[src]
                    if now - r.arrival_time >= 1500 and len(old) < 8:
                        cl = "-" if src not in sset else ("c" if cached[src] else ("h" if src in warm_slots else "d"))
                        try:
                            c = get_num_cached(r)
                        except Exception:  # noqa: BLE001
                            c = -1
                        old.append("%d:%dk:%s:%d:%s" % (pos, r.num_prompt_tokens // 1000, cl, c, r.status))
                _log("edf: queue %d waiting, %d slots, on=%s, free %d: %s | old: %s", len(self.waiting), len(slots),
                     on, self.kv_cache_manager.block_pool.get_num_free_blocks(), " ".join(out), " ".join(old))
            except Exception as e:  # noqa: BLE001
                _log("edf: queue snapshot failed %r", e)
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
        if warm_slots:
            state["n_warm"] += 1
            if state["n_warm"] in (1, 2, 5, 20, 100, 500, 2000):
                _log("edf: host-warm move #%d: %d of %d slots go ahead on their host copy, %d books tracked",
                     state["n_warm"], len(warm_slots), len(slots), len(warm))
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

    # While a second look prefills, other requests must not wait for the whole of it (prefill is serial: the
    # request first in the running list takes the step's token budget; c44_h2_k2.9: summaries up to 5.7 x their
    # solo estimate against 1.9 x without second looks). Upstream's long_prefill_token_threshold caps the prefill
    # tokens of one request per step, so with the cap at one block a second request gets the other half of the
    # 2176-token step. The cap is set only on steps where a second look is prefilling and another request is
    # prefilling too or waits; with only waiting requests it is a probe every SL_PROBE steps (a waiting request
    # that has no room would otherwise halve the second look for nothing).
    sl_chunk = int(os.environ.get("AISC_RECHECK_CHUNK", "1088"))
    sl_probe = int(os.environ.get("AISC_RECHECK_PROBE", "5"))
    orig_schedule = Scheduler.schedule
    sl = {"thr0": None, "broken": False, "skip": 0, "n_cap": 0, "n_probe": 0, "n_hit": 0}

    def _others_prefilling(self):
        # (a second look is prefilling, another request prefills behind it in the running order, any other
        # request is prefilling). A request ahead of the second look takes the budget first and needs no cap.
        seen_sl = behind = other = False
        for r in self.running:
            if r.num_computed_tokens < r.num_prompt_tokens:
                if s_of(r) < S:
                    seen_sl = True
                else:
                    other = True
                    if seen_sl:
                        behind = True
        return seen_sl, behind, other

    def schedule(self, *a, **kw):
        probe = False
        if sl_chunk > 0 and not sl["broken"]:
            try:
                cfg = self.scheduler_config
                if sl["thr0"] is None:
                    sl["thr0"] = cfg.long_prefill_token_threshold
                want = sl["thr0"]
                seen_sl, behind, other = _others_prefilling(self)
                if seen_sl:
                    if behind:
                        want = sl_chunk
                    elif not other and len(self.waiting) > 0:
                        if sl["skip"] > 0:
                            sl["skip"] -= 1
                        else:
                            want = sl_chunk
                            probe = True
                if want != sl["thr0"]:
                    sl["n_cap"] += 1
                    if sl["n_cap"] in (1, 100, 1000, 10000, 100000):
                        _log("edf: second look shares the prefill step (#%d; probes %d, admitted on a probe %d)",
                             sl["n_cap"], sl["n_probe"], sl["n_hit"])
                if cfg.long_prefill_token_threshold != want:
                    cfg.long_prefill_token_threshold = want
            except Exception as e:  # noqa: BLE001
                sl["broken"] = True
                probe = False
                _log("edf: second-look step sharing disabled after error %r", e)
                try:
                    if sl["thr0"] is not None:
                        self.scheduler_config.long_prefill_token_threshold = sl["thr0"]
                except Exception:  # noqa: BLE001
                    pass
        out = orig_schedule(self, *a, **kw)
        if probe:
            try:
                sl["n_probe"] += 1
                if _others_prefilling(self)[2]:
                    sl["n_hit"] += 1
                else:
                    sl["skip"] = max(0, sl_probe - 1)
            except Exception:  # noqa: BLE001
                sl["broken"] = True
        return out

    Scheduler.schedule = schedule
