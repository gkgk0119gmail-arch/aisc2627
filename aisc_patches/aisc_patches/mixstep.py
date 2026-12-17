"""AISC_MIX=N — EXPERIMENTAL (default off): while a request is decoding, every step carries a small prefill chunk.

A decode step reads all the weights once whatever its batch is (~60 ms on the local 3090, ~31 ms inferred for the
A100), and with one or two long books in the KV pool only one or two summaries decode at a time. With the shipped
cadence (2176-token chunks on every 2nd step) a summary gets two decode steps per ~2 s while another book prefills,
so most of its ~500 steps run after that prefill has finished: as decode-only steps (evaluated runs: ~1350 s of
4300 s with MTP, ~2350 s of 5300 s without). Here, as long as at least one running request is decoding, the prefill
chunk of a step is limited to N tokens per decoding request (at most AISC_MIX_MAX) and the prefill interval is not
applied, so each decode step also moves the next book forward by a sub-block chunk and the weights are read once for
both. With no decoder the full `--max-num-batched-tokens` chunk and the configured interval are used as before.

N should divide the 1088-token block (272, 544): upstream's block-aligned split lets a chunk advance inside a block
and re-aligns at the next boundary. Scheduling only: outputs are unchanged. Any error disables the patch for good.

Every AISC_MIX_LOG (1000) steps a line reports, per step class, the number of steps, the mean spacing of schedule()
calls and the tokens moved:  full = prefill chunk without decoders, mix = prefill + decodes, dec = decode-only.
"""
import os
import time


def enable(log):
    from vllm.v1.core.sched.scheduler import Scheduler

    N = int(os.environ.get("AISC_MIX", "0"))
    N_MAX = int(os.environ.get("AISC_MIX_MAX", "1088"))
    EVERY = int(os.environ.get("AISC_MIX_LOG", "1000"))
    st = {"broken": False, "t_prev": None, "cls": None, "n": 0,
          "acc": {c: [0, 0.0, 0, 0] for c in ("full", "mix", "dec", "idle")}}   # steps, seconds, prefill tok, decode reqs

    orig_schedule = Scheduler.schedule

    def account(now):
        if st["t_prev"] is not None and st["cls"] is not None:
            dt = now - st["t_prev"]
            if dt < 30.0:
                st["acc"][st["cls"]][1] += dt
        st["t_prev"] = now

    def classify(out):
        pre = dec = 0
        for n in out.num_scheduled_tokens.values():
            if n > 8:
                pre += n
            else:
                dec += 1
        c = "idle" if not (pre or dec) else ("dec" if not pre else ("mix" if dec else "full"))
        a = st["acc"][c]
        a[0] += 1; a[2] += pre; a[3] += dec
        st["cls"] = c
        st["n"] += 1
        if st["n"] % EVERY == 0:
            parts = []
            for k in ("full", "mix", "dec"):
                s, t, p, d = st["acc"][k]
                if s:
                    parts.append("%s %d steps %.1f ms/step %d prefill tok %.2f dec/step" % (k, s, 1e3 * t / s, p, d / s))
                st["acc"][k] = [0, 0.0, 0, 0]
            log("mix: last %d steps: %s", EVERY, "; ".join(parts))

    def schedule(self, *args, **kwargs):
        if st["broken"]:
            return orig_schedule(self, *args, **kwargs)
        saved = None
        try:
            account(time.monotonic())
            n_dec = sum(1 for r in self.running if not r.is_prefill_chunk)
            if n_dec and N > 0:
                cfg = self.scheduler_config
                saved = (cfg.long_prefill_token_threshold, self.adaptive_long_prefill_threshold,
                         self.local_prefill_interval, self.max_num_scheduled_tokens)
                thr = min(N_MAX, N * n_dec)
                # Token budget of the step = what the decoders take + one chunk. With the full budget the tokens a
                # small chunk leaves over admit further cold requests, several books then prefill side by side,
                # the pool thrashes and their siblings miss the prefix cache (mix_b8_m272: hit rate 50 % -> 13 %).
                need = 0
                chunk = thr
                first = None
                for r in self.running:
                    left = r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
                    if r.is_prefill_chunk:
                        if first is None:
                            first = r
                            chunk = min(thr, max(left, 0))
                    else:
                        need += max(left, 0)
                # the threshold must be in place before the split is asked: with the full chunk limit it treats a
                # block as "fits into one chunk" and returns 0 tokens for a chunk that stays inside a block
                cfg.long_prefill_token_threshold = thr
                self.adaptive_long_prefill_threshold = False
                self.local_prefill_interval = 1
                if first is not None and self.need_mamba_block_aligned_split and chunk > 0:
                    chunk = self._mamba_block_aligned_split(first, chunk)
                    if chunk <= 0:
                        chunk = min(thr, max(first.num_tokens_with_spec + first.num_output_placeholders
                                             - first.num_computed_tokens, 1))
                self.max_num_scheduled_tokens = min(saved[3], need + max(chunk, 1))
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            saved = None
            log("mix: disabled (%s: %s)", type(e).__name__, e)
        try:
            out = orig_schedule(self, *args, **kwargs)
        finally:
            if saved is not None:
                (self.scheduler_config.long_prefill_token_threshold, self.adaptive_long_prefill_threshold,
                 self.local_prefill_interval, self.max_num_scheduled_tokens) = saved
        try:
            classify(out)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            log("mix: disabled in accounting (%s: %s)", type(e).__name__, e)
        return out

    Scheduler.schedule = schedule
    log("patch enabled: AISC_MIX=%d tokens per decoding request and step (max %d)", N, N_MAX)
