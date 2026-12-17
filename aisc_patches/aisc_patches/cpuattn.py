"""AISC_CPUATTN — decode rows attend to the bulk of their context on the CPU, from the host copy of the KV cache.

A request that has finished its prompt needs, per step, attention of its 1 + K new rows over the whole context in
every attention layer. That is what keeps its KV blocks pinned in the GPU pool while it generates. The full prompt
blocks of such a request are also in the host offload store (FP8, same bytes). Here the attention over those blocks
("body") is computed on the CPU (libcpuattn.so, AVX2, exact), the attention over the rest ("tail": the partial last
prompt block and the generated tokens, still on the GPU) by a second FlashInfer decode wrapper, and the two are
merged with their log-sum-exp weights.

Modes:
  AISC_CPUATTN=verify  compute both ways for eligible requests, log the difference, keep the stock result.
                       Nothing is released; outputs are unchanged.
  AISC_CPUATTN=on      use the merged result and release the body blocks of such requests to the pool.

Any error disables the path for good (stock path from then on; requests already converted in "on" mode cannot go
back, so "on" raises instead of continuing with wrong attention).
"""
import ctypes
import dataclasses
import os
import sys
import time


def _log(msg, *args):
    print("[aisc] " + (msg % args if args else msg), file=sys.stderr, flush=True)


class _Req(ctypes.Structure):
    _fields_ = [("blocks", ctypes.c_void_p), ("nblocks", ctypes.c_int), ("ntok", ctypes.c_int),
                ("q", ctypes.c_void_p), ("out", ctypes.c_void_p), ("lse", ctypes.c_void_p)]


def _physical_cores():
    try:
        cpus = os.sched_getaffinity(0)
        seen = set()
        for c in cpus:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                seen.add(f.read().strip())
        n = len(seen)
    except Exception:  # noqa: BLE001
        n = os.cpu_count() or 1
    try:  # cgroup v2 quota
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, p = f.read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(p))))
    except Exception:  # noqa: BLE001
        pass
    return n


class Entry:
    __slots__ = ("rid", "req", "nb", "keys", "ctx", "chunk_ids", "ptrs", "age", "released")

    def __init__(self, rid, req, nb, keys, ctx, chunk_ids):
        self.rid, self.req, self.nb, self.keys, self.ctx, self.chunk_ids = rid, req, nb, keys, ctx, chunk_ids
        self.ptrs = {}       # layer slot -> ctypes array of block addresses
        self.age = 0         # schedule() calls since registration
        self.released = False


ST = {"mode": None, "broken": False, "conn": None, "worker": None, "kvc": None, "cpu_tensors": None,
      "reg": {}, "dying": [], "cur": None, "lib": None, "slot_of": {}, "res": None,
      "n_steps": 0, "n_calls": 0, "n_rel": 0, "b_rel": 0, "t_cpu": 0.0, "max_diff": 0.0, "sum_diff": 0.0, "n_diff": 0, "skip_shape": 0}


def enable(log=_log):
    import numpy as np
    import torch
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as off_sched
    from vllm.v1.attention.backends import flashinfer as fi
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_offload.base import LookupResult
    from vllm.v1.kv_offload.cpu import gpu_worker as off_worker
    from vllm.v1.request import RequestStatus
    from vllm.v1.worker.gpu import model_runner as mr

    mode = os.environ.get("AISC_CPUATTN", "")
    if mode not in ("verify", "on"):
        return
    ST["mode"] = mode
    MIN_PROMPT = int(os.environ.get("AISC_CPUATTN_MIN_PROMPT", "16384"))
    MIN_OUT = int(os.environ.get("AISC_CPUATTN_MIN_OUT", "4"))
    BPJ = int(os.environ.get("AISC_CPUATTN_PPJ", "8"))            # pages (64 tokens) per kernel job
    REL_AGE = int(os.environ.get("AISC_CPUATTN_REL_AGE", "2"))
    LOG_EVERY = int(os.environ.get("AISC_CPUATTN_LOG", "500"))
    nth = int(os.environ.get("AISC_CPUATTN_THREADS", "0")) or max(1, _physical_cores() - 2)
    MIN_THREADS = int(os.environ.get("AISC_CPUATTN_MIN_THREADS", "12"))
    if nth < MIN_THREADS:
        log("cpuattn: only %d CPU threads available (< %d), staying on the stock path", nth, MIN_THREADS)
        return
    try:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcpuattn.so"))
        lib.ca_init.argtypes = [ctypes.c_int] * 4 + [ctypes.c_long] * 3 + [ctypes.c_int]
        lib.ca_run.argtypes = [ctypes.POINTER(_Req), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
        lib.ca_set_spin.argtypes = [ctypes.c_long]
        lib.ca_set_spin(int(os.environ.get("AISC_CPUATTN_SPIN", "60000")))   # ~3 ms of pause loops between layer calls
    except OSError as e:
        log("cpuattn: disabled, cannot load libcpuattn.so: %r", e)
        return
    ST["lib"] = lib
    reg = ST["reg"]

    def broken(where, e):
        ST["broken"] = True
        log("cpuattn: DISABLED after error in %s: %r", where, e)
        if mode == "on" and any(x.released for x in reg.values()):
            raise RuntimeError("cpuattn failed with released blocks") from e

    # ---- scheduler side ------------------------------------------------------------------------------------
    orig_conn_init = off_sched.OffloadingConnectorScheduler.__init__

    def conn_init(self, *a, **kw):
        orig_conn_init(self, *a, **kw)
        ST["conn"] = self

    off_sched.OffloadingConnectorScheduler.__init__ = conn_init

    def attn_group(conn):
        g = getattr(conn, "_aisc_attn_group", None)
        if g is None:
            fa = conn._full_attention_groups
            cfgs = conn.config.kv_group_configs
            cand = [i for i, c in enumerate(cfgs) if c.group_idx in fa]
            if len(cand) != 1:
                raise RuntimeError(f"expected one full-attention offload group, got {cand}")
            g = conn._aisc_attn_group = cand[0]
            log("cpuattn: attention offload group %d (kv group %d, %d tokens per chunk)", g, cfgs[g].group_idx,
                cfgs[g].tokens_per_chunk)
        return g

    def release(e, conn):
        try:
            conn.manager.complete_load(e.keys, e.ctx)
        except Exception as ex:  # noqa: BLE001
            log("cpuattn: unpin failed for %s: %r", e.rid, ex)

    def after_schedule(sched):
        conn = ST["conn"]
        if conn is None or ST["broken"]:
            return
        dying = ST["dying"]
        with conn._manager_locked():
            # entries whose request is gone: stop using them now, unpin two schedule() calls later
            for item in list(dying):
                item[1] -= 1
                if item[1] <= 0:
                    release(item[0], conn)
                    dying.remove(item)
            for rid, e in list(reg.items()):
                r = e.req
                e.age += 1
                if r.status != RequestStatus.RUNNING or r.num_computed_tokens < r.num_prompt_tokens:
                    del reg[rid]
                    dying.append([e, 2])
            if mode == "on":
                # two schedule() calls after registration every step in flight is on the CPU path: give the blocks back
                for e in reg.values():
                    if not e.released and e.age >= REL_AGE:
                        am = sched.kv_cache_manager.coordinator.single_type_managers[conn.config.kv_group_configs[attn_group(conn)].group_idx]
                        am._remove_blocks_in_range(e.rid, 0, e.nb)
                        e.released = True
                        ST["n_rel"] += 1
                        ST["b_rel"] += e.nb
            if len(reg) >= 16:
                return
            g = attn_group(conn)
            cfg = conn.config.kv_group_configs[g]
            bt = cfg.tokens_per_chunk
            for r in sched.running:
                rid = r.request_id
                if rid in reg or r.num_prompt_tokens < MIN_PROMPT or r.is_prefill_chunk:
                    continue
                if r.num_computed_tokens < r.num_prompt_tokens + MIN_OUT:
                    continue
                tries = getattr(r, "_aisc_ca_tries", 0)
                if tries > 50:
                    continue
                r._aisc_ca_tries = tries + 1
                stt = conn._req_status.get(rid)
                if stt is None:
                    continue
                nb = r.num_prompt_tokens // bt
                keys = stt.group_states[g].offload_keys[:nb]
                if nb < 1 or len(keys) < nb:
                    continue
                mgr = conn.manager
                if any(mgr.lookup(k, stt.req_context) != LookupResult.HIT for k in keys):
                    continue
                spec = mgr._prepare_load(keys, stt.req_context, record_access=False)   # pins the chunks
                e = Entry(rid, r, nb, list(keys), stt.req_context, np.asarray(spec.chunk_ids, dtype=np.int64))
                if len(e.chunk_ids) != nb:
                    release(e, conn)
                    raise RuntimeError("chunk id count mismatch")
                reg[rid] = e
                if len(reg) == 1 or ST["n_steps"] < 3:
                    log("cpuattn: request %s registered: %d prompt tokens, %d body blocks on the host", rid[:12],
                        r.num_prompt_tokens, nb)

    orig_schedule = Scheduler.schedule

    def schedule(self, *a, **kw):
        out = orig_schedule(self, *a, **kw)
        try:
            after_schedule(self)
        except Exception as e:  # noqa: BLE001
            broken("schedule", e)
        return out

    Scheduler.schedule = schedule

    # ---- worker side ---------------------------------------------------------------------------------------
    orig_w_init = off_worker.CPUOffloadingWorker.__init__

    def w_init(self, kv_caches, *a, **kw):
        orig_w_init(self, kv_caches, *a, **kw)
        try:
            ST["worker"], ST["kvc"] = self, kv_caches
            for v in vars(self).values():
                ct = getattr(v, "cpu_tensors", None)
                if ct:
                    ST["cpu_tensors"] = ct
                    break
            ct = ST["cpu_tensors"]
            log("cpuattn: host store has %d canonical tensors, row stride %d B, %d rows", len(ct), ct[0].stride(0),
                ct[0].shape[0])
        except Exception as e:  # noqa: BLE001
            broken("worker init", e)

    off_worker.CPUOffloadingWorker.__init__ = w_init

    orig_prepare = mr.GPUModelRunner.prepare_inputs

    def prepare_inputs(self, scheduler_output, batch_req_state, *a, **kw):
        ST["cur"] = batch_req_state.req_ids
        return orig_prepare(self, scheduler_output, batch_req_state, *a, **kw)

    mr.GPUModelRunner.prepare_inputs = prepare_inputs

    class Res:
        """Per-process buffers and the tail wrapper (a causal prefill wrapper: any number of query rows per request)."""

        def __init__(self, builder, HQ, KVH, D):
            dev = builder.device
            self.HQ, self.KVH, self.D = HQ, KVH, D
            cap = 64                                                    # query rows per step on the CPU path
            self.cap = cap
            self.q_pin = torch.empty(cap, HQ, D, dtype=torch.float32).pin_memory()
            self.o_pin = torch.empty(cap, HQ, D, dtype=torch.float32).pin_memory()
            self.l_pin = torch.empty(cap, HQ, dtype=torch.float32).pin_memory()
            ws = int(os.environ.get("AISC_CPUATTN_WS_MB", "64")) << 20
            self.tail = BatchPrefillWithPagedKVCacheWrapper(
                torch.empty(ws, dtype=torch.uint8, device=dev), fi.get_flashinfer_layout_string(builder.kv_cache_layout),
                backend="auto")
            self.inited = False

    class Step:
        __slots__ = ("entries", "qls", "tok_idx", "n")

    PPB = 1088 // 64
    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        if ST["broken"] or not reg:
            return orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        rows = None
        cm = common_attn_metadata
        try:
            cur = ST["cur"]
            if cur is not None and self.page_size == 64:
                rows = [(r, reg[rid]) for r, rid in enumerate(cur[:cm.num_reqs]) if rid in reg]
            if rows and mode == "on":
                # the stock kernels see only the tail of these rows: shift their pages to the front, shorten them
                bt = cm.block_table_tensor.clone()
                sl = cm.seq_lens.clone()
                ub = cm.seq_lens_cpu_upper_bound
                ub = ub.clone() if ub is not None else None
                for r, e in rows:
                    p0 = e.nb * PPB
                    bt[r, : bt.shape[1] - p0] = cm.block_table_tensor[r, p0:]
                    sl[r] -= e.nb * 1088
                    if ub is not None:
                        ub[r] -= e.nb * 1088
                cm = dataclasses.replace(cm, block_table_tensor=bt, seq_lens=sl, seq_lens_cpu_upper_bound=ub)
        except Exception as e:  # noqa: BLE001
            broken("build/pre", e)
            rows = None
        md = orig_build(self, common_prefix_len, cm, *a, **kw)
        if not rows or ST["broken"]:
            return md
        try:
            R = ST["res"]
            if R is None:
                R = ST["res"] = Res(self, self.num_qo_heads, self.num_kv_heads, self.head_dim)
            page = self.page_size
            indptr = self.paged_kv_indptr.np
            last = self.paged_kv_last_page_len.np
            qs = cm.query_start_loc_cpu.numpy()
            bt = cm.block_table_tensor
            qo, new_ptr = [0], [0]
            cols_r, cols_c, new_last, lens, toks, qls, ents = [], [], [], [], [], [], []
            for r, e in rows:
                ql = int(qs[r + 1] - qs[r])
                if qo[-1] + ql > R.cap:
                    if mode == "on":
                        raise RuntimeError("more CPU-path query rows than the buffers hold")
                    break
                npages = int(indptr[r + 1] - indptr[r])
                p0 = 0 if mode == "on" else e.nb * PPB
                n = npages - p0
                tail_len = (n - 1) * page + int(last[r])
                if n < 1 or tail_len < ql:
                    raise RuntimeError(f"row {r}: {npages} pages, body {e.nb * PPB}, {ql} query rows")
                cols_r.append(np.full(n, r, dtype=np.int64))
                cols_c.append(np.arange(p0, npages, dtype=np.int64))
                new_ptr.append(new_ptr[-1] + n)
                qo.append(qo[-1] + ql)
                new_last.append(int(last[r]))
                lens.append(tail_len)
                toks.extend(range(int(qs[r]), int(qs[r + 1])))
                qls.append(ql)
                ents.append(e)
            if not ents:
                return md
            ri = torch.from_numpy(np.concatenate(cols_r)).to(bt.device, non_blocking=True)
            ci = torch.from_numpy(np.concatenate(cols_c)).to(bt.device, non_blocking=True)
            R.tail.plan(
                qo_indptr=torch.tensor(qo, dtype=torch.int32),
                paged_kv_indptr=torch.tensor(new_ptr, dtype=torch.int32),
                paged_kv_indices=bt[ri, ci].to(torch.int32).contiguous(),
                paged_kv_last_page_len=torch.tensor(new_last, dtype=torch.int32),
                seq_lens=torch.tensor(lens, dtype=torch.int32),
                num_qo_heads=self.num_qo_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim_qk=self.head_dim,
                page_size=page,
                causal=True,
                sm_scale=self.sm_scale,
                window_left=self.window_left,
                logits_soft_cap=self.logits_soft_cap,
                q_data_type=self.q_data_type_prefill,
                kv_data_type=self.kv_cache_dtype,
                o_data_type=self.model_config.dtype,
                fixed_split_size=self.prefill_fixed_split_size,
                disable_split_kv=self.disable_split_kv,
            )
            s = Step()
            s.entries, s.qls, s.n = ents, qls, qo[-1]
            s.tok_idx = torch.tensor(toks, dtype=torch.int64, device=bt.device)
            md._aisc_ca = s
            ST["n_steps"] += 1
        except Exception as e:  # noqa: BLE001
            broken("build", e)
        return md

    fi.FlashInferMetadataBuilder.build = build

    def slot_of(kv_cache):
        """Canonical tensor index of a layer's cache tensor (host rows hold the same bytes per block)."""
        p = kv_cache.data_ptr()
        t = ST["slot_of"].get(p)
        if t is None:
            for i, ct in enumerate(ST["kvc"].tensors):
                if ct.tensor.data_ptr() == p:
                    t = i
                    break
            if t is None:
                raise RuntimeError("layer cache tensor not among the canonical tensors")
            ST["slot_of"][p] = t
        return t

    def init_lib(R, kv, t):
        k8, v8 = kv[0].view(torch.uint8), kv[1].view(torch.uint8)
        hnd = k8.stride(1) > k8.stride(2)
        sp, sh, stt = k8.stride(0), k8.stride(1 if hnd else 2), k8.stride(2 if hnd else 1)
        if v8.data_ptr() - k8.data_ptr() != R.D or k8.shape[-1] != R.D or k8.stride(3) != 1:
            raise RuntimeError("unexpected K/V page layout")
        host = ST["cpu_tensors"][t]
        if host.shape[1] != sp * PPB:
            raise RuntimeError(f"host block is {host.shape[1]} B, GPU block {sp * PPB} B")
        rc = lib.ca_init(R.KVH, R.HQ // R.KVH, 64, PPB, sp, sh, stt, nth)
        if rc != 0:
            raise RuntimeError(f"ca_init failed: {rc}")
        R.inited = True
        log("cpuattn: kernel ready (%s layout, strides %d/%d/%d, %d threads, mode %s)", "HND" if hnd else "NHD", sp, sh,
            stt, nth, mode)

    orig_forward = fi.FlashInferImpl.forward

    def forward(self, layer, *a, **kw):
        md = kw["attn_metadata"] if "attn_metadata" in kw else (a[4] if len(a) > 4 else None)
        s = getattr(md, "_aisc_ca", None)
        if s is None or ST["broken"]:
            return orig_forward(self, layer, *a, **kw)
        R = ST["res"]
        n = s.n
        ev = qsel = None
        try:
            query = kw["query"] if "query" in kw else a[0]
            kv_cache = kw["kv_cache"] if "kv_cache" in kw else a[3]
            output = kw["output"] if "output" in kw else a[5]
            if any(getattr(layer, nm, None) not in (None, 1.0) for nm in ("_k_scale_float", "_v_scale_float")):
                raise RuntimeError("KV scales are not 1.0")
            qsel = query.view(-1, R.HQ, R.D)[s.tok_idx]
            R.q_pin[:n].copy_(qsel.float(), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
        except Exception as e:  # noqa: BLE001
            broken("forward/pre", e)
        ret = orig_forward(self, layer, *a, **kw)
        if ev is None or ST["broken"]:
            return ret
        try:
            kvc = kv_cache.view(torch.float8_e4m3fn) if kv_cache.dtype == torch.uint8 else kv_cache
            kv = kvc.permute(*md.kv_cache_layout.layer_view_order).split(R.D, dim=-1)
            o_t, l_t = R.tail.run(qsel.contiguous(), kv, return_lse=True)        # attention over the GPU tail
            t = slot_of(kv_cache)
            if not R.inited:
                init_lib(R, kv, t)
            host = ST["cpu_tensors"][t]
            base, stride = host.data_ptr(), host.stride(0)
            arr = (_Req * len(s.entries))()
            off = 0
            for i, e in enumerate(s.entries):
                p = e.ptrs.get(t)
                if p is None:
                    p = e.ptrs[t] = (ctypes.c_void_p * e.nb)(*[int(base + c * stride) for c in e.chunk_ids])
                arr[i] = _Req(ctypes.cast(p, ctypes.c_void_p), e.nb, e.nb * 1088,
                              R.q_pin.data_ptr() + off * R.HQ * R.D * 4, R.o_pin.data_ptr() + off * R.HQ * R.D * 4,
                              R.l_pin.data_ptr() + off * R.HQ * 4)
                off += s.qls[i]
            ev.synchronize()
            t0 = time.perf_counter()
            i = 0
            while i < len(s.entries):          # runs of requests with the same number of query rows
                j = i
                while j < len(s.entries) and s.qls[j] == s.qls[i]:
                    j += 1
                rc = lib.ca_run(ctypes.cast(ctypes.byref(arr, i * ctypes.sizeof(_Req)), ctypes.POINTER(_Req)), j - i,
                                s.qls[i], float(self.scale), BPJ)
                if rc != 0:
                    raise RuntimeError(f"ca_run failed: {rc}")
                i = j
            ST["t_cpu"] += time.perf_counter() - t0
            dev = output.device
            o_c = R.o_pin[:n].to(dev, non_blocking=True)
            l_c = R.l_pin[:n].to(dev, non_blocking=True)
            l_t = l_t.view(n, R.HQ).float()
            m = torch.maximum(l_c, l_t)
            wa, wb = torch.exp2(l_c - m), torch.exp2(l_t - m)
            merged = (o_c * wa.unsqueeze(-1) + o_t.view(n, R.HQ, R.D).float() * wb.unsqueeze(-1)) / (wa + wb).unsqueeze(-1)
            out3 = output.view(-1, R.HQ, R.D)
            ST["n_calls"] += 1
            if mode == "verify":
                ref = out3[s.tok_idx].float()
                d = ((merged - ref).norm() / ref.norm().clamp_min(1e-9)).item()
                ST["max_diff"] = max(ST["max_diff"], d)
                ST["sum_diff"] += d
                ST["n_diff"] += 1
                if ST["n_calls"] <= 9 or ST["n_calls"] % LOG_EVERY == 0:
                    log("cpuattn verify: call %d slot %d rows %d (%d requests): rel diff %.2e (mean %.2e, max %.2e), body "
                        "weight %.3f, cpu %.1f ms/call", ST["n_calls"], t, n, len(s.entries), d,
                        ST["sum_diff"] / ST["n_diff"], ST["max_diff"], (wa / (wa + wb)).mean().item(),
                        1e3 * ST["t_cpu"] / ST["n_calls"])
            else:
                out3[s.tok_idx] = merged.to(out3.dtype)
                if ST["n_calls"] <= 2 or ST["n_calls"] % LOG_EVERY == 0:
                    log("cpuattn: %d calls, %d steps, cpu %.1f ms/call, %d requests live, %d released (%d blocks)",
                        ST["n_calls"], ST["n_steps"], 1e3 * ST["t_cpu"] / ST["n_calls"], len(reg), ST["n_rel"], ST["b_rel"])
        except Exception as e:  # noqa: BLE001
            broken("forward/post", e)
        return ret

    fi.FlashInferImpl.forward = forward

    # ---- no CUDA-graph replay while a request is on the CPU path (Python hooks do not run inside a replay) ----
    from vllm.v1.worker.gpu import cudagraph_utils as cgu

    orig_dispatch = cgu.CudaGraphManager.dispatch

    def dispatch(self, num_reqs, num_tokens, *a, **kw):
        desc = orig_dispatch(self, num_reqs, num_tokens, *a, **kw)
        if reg and not ST["broken"] and desc.cg_mode != cgu.CUDAGraphMode.NONE:
            return cgu.BatchExecutionDescriptor(cg_mode=cgu.CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs,
                                                num_active_loras=desc.num_active_loras)
        return desc

    cgu.CudaGraphManager.dispatch = dispatch
    log("cpuattn: mode %s, %d threads, min prompt %d tokens", mode, nth, MIN_PROMPT)
