"""AISC_TPOT_GUARD=1: per-request TPOT budget for the scheduler (needs --prefill-schedule-interval >= 2).

The evaluation checks each request's TPOT = (e2e - ttft) / (output tokens - 1) against 10 x the single-run value.
A step that carries a 2176-token prefill chunk deep into a long book takes 10-15 x a pure decode step, so a short
answer (4-6 tokens, max_tokens 128) whose few decode steps land on such steps gets a mean TPOT of 300-600 ms
(seen locally without MTP: c13_all86_k3 TPOT max 436 ms, 48 requests > 250 ms).

Before each schedule() this guard projects, for every request that is decoding, its mean TPOT if the next step
carried a prefill chunk:  (time since its first token + estimated mixed-step time) / (its output tokens so far).
If any projection exceeds the budget T, prefill is held for this step (the decode-only step is cheap and lowers
everybody's mean); otherwise the step goes as vLLM / the prefill interval decide. A short answer is therefore
decoded with pure decode steps, and a long one absorbs a mixed step only when its average has room for it.

T = AISC_TPOT_K (default 5) x the measured pure-decode step time (self-calibrated, EMA), at least AISC_TPOT_MIN_MS.
Step times are taken from the spacing of schedule() calls. The mixed-step estimate is an EMA per 16k-token bucket
of the prefilling request's position. AISC_TPOT_MAX_HOLD (default 48) consecutive holds force one prefill step,
so prefill cannot starve. Scheduling only: outputs are unchanged.
"""
import os
import time


def enable(log):
    from vllm.v1.core.sched.scheduler import Scheduler

    K = float(os.environ.get("AISC_TPOT_K", "5"))
    t_min = float(os.environ.get("AISC_TPOT_MIN_MS", "40")) / 1000.0
    t_fixed = float(os.environ.get("AISC_TPOT_MS", "0")) / 1000.0
    max_hold = int(os.environ.get("AISC_TPOT_MAX_HOLD", "48"))
    free_psi = os.environ.get("AISC_TPOT_FREE", "0") == "1"
    B = 16384
    st = {"t_prev": None, "prev": None, "d": None, "m": {}, "first": {}, "holds": 0, "n_hold": 0, "n_steps": 0,
          "n_forced": 0, "last_log": 0.0}

    def m_est(bucket):
        m = st["m"]
        if bucket is not None and bucket in m:
            return m[bucket]
        if bucket is not None:
            below = [v for b, v in m.items() if b <= bucket]
            if below:
                return max(below)
        return max(m.values()) if m else None

    orig = Scheduler.schedule

    def fail(where, e):
        # a bug in the guard's own bookkeeping must never take the engine down: switch the guard off for good
        if not st.get("failed"):
            st["failed"] = True
            log("tpot_guard: disabled after internal error in %s: %r", where, e)

    def account(now):
        prev = st["prev"]
        if prev is not None and st["t_prev"] is not None:
            dt = now - st["t_prev"]
            kind, bucket = prev
            if dt < 5.0:
                if kind == "d":
                    st["d"] = dt if st["d"] is None else 0.9 * st["d"] + 0.1 * dt
                elif kind == "m":
                    old = st["m"].get(bucket)
                    st["m"][bucket] = dt if old is None else 0.7 * old + 0.3 * dt

    def decide(self, now):
        running = self.running
        decoding = [r for r in running if r.num_output_tokens > 0]
        first = st["first"]
        for r in decoding:
            if r.request_id not in first:
                first[r.request_id] = now
        if len(first) > 4 * (len(running) + 16):
            live = {r.request_id for r in running}
            for rid in [x for x in first if x not in live]:
                del first[rid]
        pf = [r for r in running if r.num_output_tokens == 0]
        bucket = (pf[0].num_computed_tokens // B) if pf else None
        hold = False
        T = None
        if decoding and (pf or self.waiting) and st["d"] is not None:
            T = t_fixed if t_fixed > 0 else max(t_min, K * st["d"])
            m = m_est(bucket)
            if m is not None and m > T:
                for r in decoding:
                    if (now - first[r.request_id] + m) / r.num_output_tokens > T:
                        hold = True
                        break
        if hold and st["holds"] >= max_hold:
            hold = False
            st["n_forced"] += 1
        return hold, T, bool(decoding)

    def classify(self, out):
        ns = out.num_scheduled_tokens
        rid, mx = max(ns.items(), key=lambda kv: kv[1]) if ns else (None, 0)
        if mx > 4:
            # position where the chunk started, of the request that carried it (it may be new on this step)
            req = self.requests.get(rid)
            b = max(req.num_computed_tokens - mx, 0) // B if req is not None else 0
            st["prev"] = ("m", b)
        else:
            st["prev"] = ("d", None) if mx > 0 else None

    def schedule(self, *args, **kwargs):
        if st.get("failed"):
            return orig(self, *args, **kwargs)
        now = time.monotonic()
        try:
            account(now)
            hold, T, has_dec = decide(self, now)
        except Exception as e:
            fail("decide", e)
            return orig(self, *args, **kwargs)
        saved = self.last_prefill_step
        if hold:
            # makes vLLM's local prefill cadence defer prefill on this step (decodes still run)
            self.last_prefill_step = self.num_executed_steps + 1
        elif free_psi and has_dec:
            self.last_prefill_step = -(10 ** 9)
        try:
            out = orig(self, *args, **kwargs)
        finally:
            # a held step carries no prefill, so nothing was stamped: put the real value back; same when the
            # free-interval override did not lead to a prefill
            if hold or self.last_prefill_step == -(10 ** 9):
                self.last_prefill_step = saved
        try:
            st["holds"] = st["holds"] + 1 if hold else 0
            st["n_steps"] += 1
            st["n_hold"] += hold
            try:
                classify(self, out)
            except Exception:
                st["prev"] = None
            st["t_prev"] = time.monotonic()
            if now - st["last_log"] > 60 and has_dec:
                st["last_log"] = now
                ms = {b * 16: round(v * 1000) for b, v in sorted(st["m"].items())}
                log("tpot_guard: T %s ms, decode step %s ms, mixed step by ctx(k) %s, held %d of %d steps "
                    "(forced %d)", None if T is None else round(T * 1000),
                    None if st["d"] is None else round(st["d"] * 1000), ms, st["n_hold"], st["n_steps"],
                    st["n_forced"])
        except Exception as e:
            fail("bookkeeping", e)
        return out

    Scheduler.schedule = schedule
    log("patch enabled: AISC_TPOT_GUARD (K %s, min %s ms, fixed %s ms, max hold %d, free interval %s)",
        K, t_min * 1000, t_fixed * 1000, max_hold, free_psi)
