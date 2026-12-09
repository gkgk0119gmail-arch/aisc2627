"""Development-only instrumentation (never enabled in the submission image; loaded only when its env var is set).

AISC_ATTN_DUMP=<dir>  Dump the real inputs of the prefill attention (query chunk, the request's FP8 K/V pages, the
                      kernel output) of every attention layer for one engine step, the first time a single cold
                      prefill reaches each context length listed in AISC_ATTN_DUMP_CTX (comma separated tokens).
                      Used offline to study quantized / sparse attention kernels on real tensors.
"""
import os
import sys


def _log(msg, *args):
    print("[aisc-lab] " + (msg % args if args else msg), file=sys.stderr, flush=True)


def attn_dump(dirpath):
    import torch
    from vllm.v1.attention.backends import flashinfer as fi

    targets = sorted(int(x) for x in os.environ.get("AISC_ATTN_DUMP_CTX", "100000").split(","))
    orig = fi.FlashInferImpl.forward
    st = {"L": None, "seen": [], "n": 0}
    os.makedirs(dirpath, exist_ok=True)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw):
        out = orig(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw)
        try:
            m = attn_metadata
            if (m is None or not targets and st["L"] is None or m.num_prefills != 1 or m.num_decodes != 0
                    or m.num_prefill_tokens < 1088):
                return out
            w = m.prefill.wrapper
            npages = int(w._paged_kv_indptr_buf[1])
            page = kv_cache.shape[-2] if kv_cache.shape[-1] == 2 * self.head_size else None
            last = int(w._paged_kv_last_page_len_buf[0])
            if st["L"] is None:
                if page is None or not targets or (npages - 1) * page + last < targets[0]:
                    return out
                targets.pop(0)
                st["L"], st["seen"] = (npages, last), []
            if st["L"] != (npages, last) or id(self) in st["seen"]:
                st["L"] = None  # the step is over
                return out
            st["seen"].append(id(self))
            idx = w._paged_kv_indices_buf[:npages].long()
            L = (npages - 1) * page + last
            rec = {
                "L": L, "page": page, "layer_idx": len(st["seen"]) - 1, "layout": str(m.kv_cache_layout),
                "kv_shape": tuple(kv_cache.shape), "kv_dtype": str(kv_cache.dtype),
                "q": query[m.num_decode_tokens:m.num_actual_tokens].detach().cpu(),
                "out": output[m.num_decode_tokens:m.num_actual_tokens].detach().cpu(),
                "kv": kv_cache[idx].detach().view(torch.uint8).cpu(),
                "scales": (float(self.scale), getattr(layer, "_q_scale_float", None),
                           getattr(layer, "_k_scale_float", None), getattr(layer, "_v_scale_float", None)),
                "heads": (self.num_heads, self.num_kv_heads, self.head_size),
            }
            path = os.path.join(dirpath, f"attn_L{L}_layer{rec['layer_idx']}.pt")
            torch.save(rec, path)
            st["n"] += 1
            _log("dumped %s q=%s kv=%s", path, tuple(rec["q"].shape), tuple(rec["kv"].shape))
        except Exception as e:  # noqa: BLE001
            _log("attn dump failed: %r", e)
        return out

    fi.FlashInferImpl.forward = forward
    _log("attention dump enabled -> %s at ctx %s", dirpath, targets)


def step_prof():
    """AISC_STEP_PROF=1 (development only): where does a decode step's wall time go?
    Synchronizes the GPU at phase boundaries, so the numbers are GPU-inclusive per phase."""
    import time

    import torch
    from vllm.v1.attention.backends import flashinfer as fi
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

    T = {"n": 0, "pre": 0.0, "exec": 0.0, "sample": 0.0, "propose": 0.0, "attn": 0.0, "attn_n": 0, "build": 0.0,
         "gap": 0.0, "last_end": None, "small": False}

    def sync():
        if not torch.cuda.is_current_stream_capturing():   # no sync while a CUDA graph is being captured
            torch.cuda.synchronize()
        return time.perf_counter()

    o_exec, o_samp = GPUModelRunner.execute_model, GPUModelRunner.sample_tokens
    o_prop = TargetDependentARSpeculator.propose
    o_fwd = fi.FlashInferImpl.forward
    o_build = fi.FlashInferMetadataBuilder.build

    def execute_model(self, scheduler_output, *a, **kw):
        ntok = sum(scheduler_output.num_scheduled_tokens.values())
        T["small"] = small = 0 < ntok <= 32
        t0 = sync()                                   # drains whatever the previous step left on the stream
        if small and T["last_end"] is not None:
            T["gap"] += t0 - T["last_end"]
        out = o_exec(self, scheduler_output, *a, **kw)
        t1 = sync()
        if small:
            T["exec"] += t1 - t0
        T["t_exec_end"] = t1
        return out

    def sample_tokens(self, *a, **kw):
        t0 = sync()
        out = o_samp(self, *a, **kw)
        t1 = sync()
        if T["small"]:
            T["sample"] += t1 - t0
            T["n"] += 1
            T["last_end"] = t1
            if T["n"] % 100 == 0:
                n = 100.0
                _log("step_prof: per decode step ms: between-steps %.1f | execute_model %.1f (of which attn build %.1f, "
                     "attn kernels %.1f in %.1f calls) | sample_tokens %.1f (of which MTP propose %.1f)",
                     T["gap"] / n * 1e3, T["exec"] / n * 1e3, T["build"] / n * 1e3, T["attn"] / n * 1e3, T["attn_n"] / n,
                     T["sample"] / n * 1e3, T["propose"] / n * 1e3)
                for k in ("gap", "exec", "sample", "propose", "attn", "build"):
                    T[k] = 0.0
                T["attn_n"] = 0
        else:
            T["last_end"] = None
        return out

    def propose(self, *a, **kw):
        t0 = sync()
        out = o_prop(self, *a, **kw)
        t1 = sync()
        if T["small"]:
            T["propose"] += t1 - t0
        return out

    def forward(self, *a, **kw):
        t0 = sync()
        out = o_fwd(self, *a, **kw)
        t1 = sync()
        if T["small"]:
            T["attn"] += t1 - t0
            T["attn_n"] += 1
        return out

    def build(self, *a, **kw):
        t0 = sync()
        out = o_build(self, *a, **kw)
        t1 = sync()
        if T["small"]:
            T["build"] += t1 - t0
        return out

    GPUModelRunner.execute_model = execute_model
    GPUModelRunner.sample_tokens = sample_tokens
    TargetDependentARSpeculator.propose = propose
    fi.FlashInferImpl.forward = forward
    fi.FlashInferMetadataBuilder.build = build
    _log("lab: step profiler on")


def layer_prof():
    """AISC_LAYER_PROF=1 (development only, run with --enforce-eager): GPU-inclusive time of a small (decode) forward
    per layer type and per sub-module."""
    import collections
    import time

    import torch
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5DecoderLayer, Qwen3_5Model

    T = collections.defaultdict(float)
    C = {"n": 0, "wrapped": False}

    def sync():
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return time.perf_counter()

    def timed(mod, name, key):
        orig = getattr(mod, name)

        def f(*a, **kw):
            if not C.get("small"):
                return orig(*a, **kw)
            t0 = sync()
            out = orig(*a, **kw)
            T[key] += sync() - t0
            return out

        setattr(mod, name, f)

    o_layer = Qwen3_5DecoderLayer.forward
    o_model = Qwen3_5Model.forward

    def layer_forward(self, hidden_states, residual, positions, **kw):
        if not C.get("small"):
            return o_layer(self, hidden_states, residual, positions, **kw)
        if not getattr(self, "_aisc_wrapped", False):
            self._aisc_wrapped = True
            if self.layer_type == "linear_attention":
                timed(self.linear_attn, "forward_cuda", "gdn.core")
            else:
                timed(self.self_attn, "forward", "attn.module(qkv+kernel+o_proj)")
            timed(self.mlp, "forward", "mlp." + self.layer_type)
            timed(self.input_layernorm, "forward_fused", "norm_in." + self.layer_type)
            timed(self.post_attention_layernorm, "forward_fused", "norm_post." + self.layer_type)
        t0 = sync()
        out = o_layer(self, hidden_states, residual, positions, **kw)
        T["layer." + self.layer_type] += sync() - t0
        return out

    def model_forward(self, input_ids, positions, *a, **kw):
        C["small"] = small = positions.shape[-1] <= 32
        t0 = sync()
        out = o_model(self, input_ids, positions, *a, **kw)
        if small:
            T["model.total"] += sync() - t0
            C["n"] += 1
            if C["n"] % 100 == 0:
                _log("layer_prof (ms per small forward, %d tokens): %s", positions.shape[-1],
                     ", ".join("%s %.2f" % (k, v / 100 * 1e3) for k, v in sorted(T.items())))
                T.clear()
        C["small"] = False
        return out

    Qwen3_5DecoderLayer.forward = layer_forward
    Qwen3_5Model.forward = model_forward
    _log("lab: layer profiler on")


def sched_prof():
    """AISC_SCHED_PROF=1 (development only): where does the engine's wall time go under load?
    Every engine step is classified by what the scheduler put into it: prefill-only, mixed (prefill chunk + decodes),
    decode-only while a cold request waits that does not fit into the free KV blocks (dec_blocked), decode-only with
    other pending prefill work (dec_pending, e.g. the cadence step), decode-only with nothing pending (dec_free).
    With async scheduling step N+1 is scheduled before step N's output is processed, so steps are kept in a FIFO and
    a step's duration is the time between consecutive update_from_output() calls. Summary every 60 s."""
    import collections
    import time

    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule
    orig_update = Scheduler.update_from_output
    C = ("prefill", "mixed", "dec_blocked", "dec_blocked_fit", "dec_pending", "dec_free")
    acc = {c: [0.0, 0, 0, 0] for c in C}          # seconds, steps, prefill tokens, decode request-steps
    fifo = collections.deque()
    st = {"idle": 0.0, "last_end": None, "last_log": time.monotonic(), "start": None, "dhist": {}}

    def schedule(self, *a, **kw):
        out = orig_schedule(self, *a, **kw)
        try:
            t = time.monotonic()
            if st["start"] is None:
                st["start"] = t
            p = d = 0
            for rid, n in out.num_scheduled_tokens.items():
                r = self.requests.get(rid)
                if r is not None and r.num_output_tokens == 0 and n > 1:
                    p += n
                else:
                    d += 1
            if p or d:
                if p and d:
                    cat = "mixed"
                elif p:
                    cat = "prefill"
                else:
                    cat = "dec_free"
                    if len(self.waiting) > 0:
                        cat = "dec_pending"
                        head = self.waiting.peek_request()
                        free = self.kv_cache_manager.block_pool.get_num_free_blocks()
                        bs = self.block_size
                        ncached = self.kv_cache_manager.get_num_cached_tokens
                        need = -(-(head.num_prompt_tokens - ncached(head)) // bs)
                        if need > free:
                            cat = "dec_blocked"
                            # would a later cold request fit right now (a candidate for backfilling)?
                            seen = set()
                            for i, w in enumerate(self.waiting):
                                if i >= 96:
                                    break
                                n = w.num_prompt_tokens
                                key = n // 2000
                                if w is head or w.num_computed_tokens or n < 20000 or key in seen:
                                    continue
                                seen.add(key)
                                if not ncached(w) and -(-n // bs) + 4 <= free:
                                    cat = "dec_blocked_fit"
                                    break
                    elif any(r.num_output_tokens == 0 for r in self.running):
                        cat = "dec_pending"
                    st["dhist"][d] = st["dhist"].get(d, 0) + 1
                fifo.append((cat, p, d, t))
        except Exception as e:  # noqa: BLE001
            _log("sched_prof error %r", e)
        return out

    def update_from_output(self, *a, **kw):
        res = orig_update(self, *a, **kw)
        t = time.monotonic()
        if fifo:
            cat, p, d, ts = fifo.popleft()
            last = st["last_end"]
            begin = ts if last is None or ts > last else last       # scheduled after the previous step ended: idle gap
            if last is not None and ts > last:
                st["idle"] += ts - last
            x = acc[cat]
            x[0] += t - begin
            x[1] += 1
            x[2] += p
            x[3] += d
        st["last_end"] = t
        if t - st["last_log"] > 60:
            st["last_log"] = t
            _log("sched_prof %.0f s | " % (t - st["start"]) + " | ".join(
                "%s %.1f s (%d steps, %d ptok, %d dreq)" % (c, *acc[c]) for c in C)
                 + " | idle %.1f s | decode-only batch sizes %s" % (st["idle"], dict(sorted(st["dhist"].items()))))
        return res

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    _log("patch enabled: AISC_SCHED_PROF")


def sib_trace():
    """AISC_SIB_TRACE=1 (development only): one line per engine step for requests that start from a long cached
    prefix (siblings of a computed book): what the scheduler gave them and when the step came back. Answers "why does
    a cached sibling take 0.2 s for one book and 0.85 s for another"."""
    import collections
    import time

    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule
    orig_update = Scheduler.update_from_output
    fifo = collections.deque()
    seen = {}

    def schedule(self, *a, **kw):
        t0 = time.monotonic()
        out = orig_schedule(self, *a, **kw)
        try:
            t = time.monotonic()
            rows = []
            for rid, n in out.num_scheduled_tokens.items():
                r = self.requests.get(rid)
                if r is None or r.num_prompt_tokens < 20000:
                    continue
                if rid not in seen:
                    ps = getattr(r, "prefill_stats", None)
                    loc = ps.num_local_cached_tokens if ps is not None else -1
                    ext = ps.num_external_cached_tokens if ps is not None else -1
                    if loc + ext < 20000:
                        seen[rid] = None
                        continue
                    seen[rid] = t
                    _log("sib %s first step: prompt %d cached local %d (mod1088 %d, mod64 %d) external %d junction %d "
                         "waited %.0f ms other running %d", rid[-12:], r.num_prompt_tokens, loc, loc % 1088, loc % 64,
                         ext, getattr(r, "shared_prefix_boundary", -1), (time.time() - r.arrival_time) * 1e3,
                         len(self.running) - 1)
                if seen[rid] is None:
                    continue
                rows.append((rid[-12:], n, r.num_computed_tokens, r.num_output_tokens))
            if rows:
                fifo.append((t, t - t0, rows, len(out.num_scheduled_tokens)))
            else:
                fifo.append(None)
        except Exception as e:  # noqa: BLE001
            _log("sib_trace error %r", e)
            fifo.append(None)
        return out

    def update_from_output(self, *a, **kw):
        res = orig_update(self, *a, **kw)
        try:
            x = fifo.popleft() if fifo else None
            if x is not None:
                t, dt, rows, nreq = x
                _log("sib step: sched %.1f ms, returned after %.0f ms, %d reqs in step | %s", dt * 1e3,
                     (time.monotonic() - t) * 1e3, nreq,
                     "; ".join("%s +%d -> computed %d, out %d" % row for row in rows))
        except Exception as e:  # noqa: BLE001
            _log("sib_trace error %r", e)
        return res

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    _log("patch enabled: AISC_SIB_TRACE")


def latefill():
    """AISC_LATEFILL=S (development only): QUALITY emulation of "identity late-layer fill" for book tokens.
    For a prefill chunk that ends >= AISC_LATEFILL_MARGIN tokens before the end of its prompt, layers >= S still run
    (so their K/V and recurrent state are written from their input) but their output is discarded for these rows:
    the residual stream stays at the layer-S state. This is what a real implementation would produce (which would
    skip the attention kernel, read-out and MLP of those layers); here nothing gets faster.
    With AISC_LAB_MODE_FILE the mode word "lf<S>" selects S per request (no word = off). Needs AISC_DCE=1."""
    import torch
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5DecoderLayer, Qwen3_5Model
    from vllm.v1.attention.backends import flashinfer as fi

    from . import dce, lab_mode

    S_ENV = int(os.environ.get("AISC_LATEFILL", "0"))
    MARGIN = int(os.environ.get("AISC_LATEFILL_MARGIN", "4096"))
    st = {"q": 0, "n": 0, "S": 0, "uses": 0}

    def split():
        m = lab_mode()
        if m is None:
            return S_ENV
        for w in m:
            if w.startswith("lf") and w[2:].isdigit():
                return int(w[2:])
        return 0

    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        md = orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        st["q"] = 0
        try:
            S = split()
            if S > 0 and md.num_prefills == 1 and md.num_prefill_tokens >= 256:
                r = common_attn_metadata.num_reqs - 1
                npages = int(self.paged_kv_indptr.np[r + 1] - self.paged_kv_indptr.np[r])
                L = (npages - 1) * self.page_size + int(self.paged_kv_last_page_len.np[r])
                if dce.REMAINING.get(L, 0) >= MARGIN:
                    st["q"], st["n"], st["S"] = md.num_prefill_tokens, common_attn_metadata.num_actual_tokens, S
        except Exception as e:  # noqa: BLE001
            _log("latefill build error %r", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
    o_layer = Qwen3_5DecoderLayer.forward
    o_model = Qwen3_5Model.forward

    def model_forward(self, *a, **kw):
        if not getattr(self, "_aisc_lf_idx", False):
            for i, layer in enumerate(self.layers):
                layer._aisc_idx = i
            self._aisc_lf_idx = True
        try:
            return o_model(self, *a, **kw)
        finally:
            if st["q"]:
                st["uses"] += 1
                if st["uses"] in (1, 200, 2000):
                    _log("latefill: emulating split S=%d on %d book rows (chunk #%d)", st["S"], st["q"], st["uses"])
            st["q"] = 0            # one model forward per built step; the MTP head must not reuse the mask

    def layer_forward(self, hidden_states, residual, positions, **kw):
        q = st["q"]
        idx = getattr(self, "_aisc_idx", -1)
        if not q or idx < st["S"] or hidden_states.shape[0] != st["n"] or torch.cuda.is_current_stream_capturing():
            return o_layer(self, hidden_states, residual, positions, **kw)
        keep = hidden_states[-q:].clone() if residual is None else hidden_states[-q:] + residual[-q:]
        h, r = o_layer(self, hidden_states, residual, positions, **kw)
        r[-q:] = keep              # the stream of the book rows stays at the split state
        h[-q:] = 0
        return h, r

    Qwen3_5Model.forward = model_forward
    Qwen3_5DecoderLayer.forward = layer_forward
    _log("patch enabled: AISC_LATEFILL (emulation; S=%d, margin %d)", S_ENV, MARGIN)
