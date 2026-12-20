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
            _log("%s %s moved to pinned host memory (UVA view), %.2f GiB at %#x", name, tuple(p.shape),
                 cpu.numel() * cpu.element_size() / 2**30, cpu.data_ptr())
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


def _xfer_check():
    """AISC_XFER_CHECK (diagnostic, default off): validate the copy descriptors of every KV offload transfer.

    Xid 31 on the shuffled 40-book run (2026-12-15, three times in 17-46 min): a compute-engine fault at a HOST
    virtual address that is not mapped on the GPU (one address lay 18.5 GiB past the end of the offload region,
    inside a glibc arena). The offload copies are the code that hands host addresses to the GPU, so check each
    descriptor against the registered host region before it is submitted and log anything outside it.
    AISC_XFER_CHECK=2 additionally fails the transfer instead of submitting it.
    """
    import numpy as np
    import vllm.v1.kv_offload.cpu.gpu_worker as gw

    mode = int(os.environ.get("AISC_XFER_CHECK", "0"))
    stream_order = os.environ.get("AISC_XFER_STREAM_ORDER", "0") == "1"
    xfer_mode = os.environ.get("AISC_XFER_MODE", "batch")     # batch (upstream) | loop (one cudaMemcpyAsync per op)
    memcpy_async = None
    if xfer_mode == "loop":
        import ctypes
        import torch
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
        memcpy_async = CudaRTLibrary().lib.cudaMemcpyAsync
        memcpy_async.restype = ctypes.c_int
        memcpy_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    H = gw.SingleDirectionOffloadingHandler
    orig_init = H.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        try:
            lo = min(t.data_ptr() for t in self.cpu_tensors)
            hi = max(t.data_ptr() + (t.shape[0] - 1) * t.stride(0) + t.shape[1] for t in self.cpu_tensors)
        except Exception as e:
            _log("xfer_check: no host range (%r)", e)
            return
        name = "GPU->CPU" if self.gpu_to_cpu else "CPU->GPU"
        inner = self._swap_blocks_batch
        st = {"n": 0, "ops": 0, "bad": 0, "glo": None, "ghi": None}
        _log("xfer_check: %s host region [%#x, %#x) %.2f GiB, fn=%s, mode=%s", name, lo, hi, (hi - lo) / 2**30,
             getattr(inner, "__name__", inner), xfer_mode)

        def checked(src, dst, sizes, **kw):
            if stream_order:
                kw["is_src_access_order_any"] = False
            try:
                s = src.numpy().astype(np.uint64); d = dst.numpy().astype(np.uint64)
                z = sizes.numpy().astype(np.uint64)
                host, gpu = (d, s) if self.gpu_to_cpu else (s, d)
                bad = (host < lo) | (host + z > hi) | (z == 0) | (z > (1 << 31))
                g0, g1 = int(gpu.min()), int((gpu + z).max())
                # device pointers never fall inside the host region; remember the range seen so far
                bad |= (gpu + z > lo) & (gpu < hi)
                if st["glo"] is not None and (g0 < st["glo"] - (64 << 30) or g1 > st["ghi"] + (64 << 30)):
                    _log("xfer_check: %s device range jumped: [%#x, %#x) vs seen [%#x, %#x)", name, g0, g1,
                         st["glo"], st["ghi"])
                st["glo"] = g0 if st["glo"] is None else min(st["glo"], g0)
                st["ghi"] = g1 if st["ghi"] is None else max(st["ghi"], g1)
                st["n"] += 1; st["ops"] += len(z)
                if st["n"] in (1, 10, 100) or st["n"] % 2000 == 0:
                    _log("xfer_check: %s transfers=%d ops=%d bad=%d device [%#x, %#x)", name, st["n"], st["ops"],
                         st["bad"], st["glo"], st["ghi"])
                if bad.any():
                    st["bad"] += 1
                    i = np.flatnonzero(bad)[:8]
                    _log("xfer_check: %s BAD DESCRIPTORS %d of %d: idx=%s host=%s gpu=%s size=%s", name,
                         int(bad.sum()), len(z), i.tolist(), [hex(int(x)) for x in host[i]],
                         [hex(int(x)) for x in gpu[i]], z[i].tolist())
                    if mode >= 2:
                        raise RuntimeError("AISC_XFER_CHECK: descriptor outside the offload region")
            except RuntimeError:
                raise
            except Exception as e:
                _log("xfer_check: check failed (%r)", e)
            if memcpy_async is None:
                return inner(src, dst, sizes, **kw)
            h = torch.cuda.current_stream().cuda_stream
            for a, b, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
                rc = memcpy_async(b, a, n, 4, h)                 # 4 = cudaMemcpyDefault (direction from UVA)
                if rc:
                    raise RuntimeError("cudaMemcpyAsync failed with code %d" % rc)

        self._swap_blocks_batch = checked

    H.__init__ = __init__


def _slot_guard():
    """AISC_SLOT_GUARD (diagnostic, default off; the hypothesis below was NOT confirmed: d6 crashed with 0 early
    reuses detected): never rewrite a host staging buffer that a queued GPU kernel has not read yet.

    The model runner hands its per-step metadata to the GPU through pinned host buffers that kernels read in place
    (UVA): `UvaBufferPool` keeps max(2, max_concurrent_batches) = 2 buffers per tensor and alternates between them,
    relying on "a buffer's GPU readers have retired before it is reused". That holds while every step runs the model
    (at most two steps are in flight), but a step with no scheduled tokens returns right after launching its staged
    writes (`execute_model`: total_num_scheduled_tokens == 0 -> `kv_connector.no_forward`), without waiting for the
    GPU. Several such steps during one long forward pass (requests waiting for a host->GPU KV load, new arrivals)
    cycle through both buffers while the write kernels of the earlier ones are still queued behind that forward
    pass; those kernels then read indices that belong to a later write or to a reallocated buffer and write through
    them into `all_token_ids`, which lives in host memory. Seen as Xid 31 (MMU fault, compute engine, read or write
    at host address = token table + garbage row * 1 MiB + position * 4) / "CUDA error: an illegal memory access" on
    the shuffled 40-book run at 4x arrival rate, 6 times out of 6 within 17-46 min; never with
    CUDA_LAUNCH_BLOCKING=1 (98 min).

    Guard: an event is recorded on the compute stream at the start of every step. Everything launched during step
    k is complete once the event of step k+1 has completed, so step k+2 (the first one that reuses step k's
    buffers) waits for that event before touching anything. In the normal two-steps-in-flight pipeline the event
    has long completed and the wait costs a query; it only blocks in the situation above, where the GPU is busy
    anyway. AISC_SLOT_GUARD=detect only counts the cases (no wait).
    """
    import time
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    mode = os.environ.get("AISC_SLOT_GUARD", "0")
    orig = GPUModelRunner.execute_model
    st = {"prev": None, "cur": None, "steps": 0, "hazards": 0, "wait": 0.0, "max": 0.0, "broken": False, "t": 0.0,
          "zero": 0}

    def execute_model(self, scheduler_output, *args, **kwargs):
        if st["broken"] or kwargs.get("dummy_run") or (len(args) > 1 and args[1]):
            return orig(self, scheduler_output, *args, **kwargs)
        try:
            st["steps"] += 1
            if scheduler_output.total_num_scheduled_tokens == 0:
                st["zero"] += 1
            ev = st["cur"]                    # recorded at the start of the previous step
            if ev is not None and not ev.query():
                st["hazards"] += 1
                if mode != "detect":
                    t0 = time.perf_counter()
                    ev.synchronize()
                    dt = time.perf_counter() - t0
                    st["wait"] += dt
                    st["max"] = max(st["max"], dt)
                now = time.monotonic()
                if st["hazards"] in (1, 10, 100) or now - st["t"] > 600:
                    st["t"] = now
                    _log("slot_guard: %d of %d steps (%d without tokens) would have reused a staging buffer early; "
                         "waited %.2f s in total, max %.3f s", st["hazards"], st["steps"], st["zero"], st["wait"],
                         st["max"])
            nxt = st["prev"] if st["prev"] is not None else torch.cuda.Event()
            st["prev"] = ev
            nxt.record()
            st["cur"] = nxt
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("slot_guard: disabled after error %r", e)
        return orig(self, scheduler_output, *args, **kwargs)

    GPUModelRunner.execute_model = execute_model


def _cow_diag():
    """AISC_COW_DIAG (diagnostic, default off): log every copy-on-write KV block copy and the geometry of the
    tensors it runs over; AISC_COW_DIAG=sync also synchronizes the device before and after the copy."""
    import torch
    import vllm.v1.worker.gpu.model_runner as mr

    mode = os.environ.get("AISC_COW_DIAG", "0")
    orig = mr.copy_kv_cache_blocks_inplace
    st = {"n": 0}

    def copy_kv_cache_blocks_inplace(kv_caches, num_blocks, kv_cache_block_copies):
        if not kv_cache_block_copies:
            return orig(kv_caches, num_blocks, kv_cache_block_copies)
        kv_caches = list(kv_caches)
        st["n"] += 1
        try:
            _log("cow: call #%d copies=%s num_blocks=%d caches=%d", st["n"], list(kv_cache_block_copies), num_blocks,
                 len(kv_caches))
            if st["n"] == 1:
                seen = set()
                for i, c in enumerate(kv_caches):
                    stg = c.untyped_storage()
                    kpb = c.shape[0] // num_blocks
                    stride = c.stride(0) * c.element_size() * kpb
                    key = (c.data_ptr(), tuple(c.shape), tuple(c.stride()))
                    if key in seen:
                        continue
                    seen.add(key)
                    _log("cow:   cache %d dev=%s shape=%s stride=%s el=%d ptr=%#x storage=[%#x,+%d] off=%d rem=%d "
                         "block_stride=%d whole_storage=%s", i, c.device, tuple(c.shape), tuple(c.stride()),
                         c.element_size(), c.data_ptr(), stg.data_ptr(), stg.nbytes(), c.storage_offset(),
                         c.shape[0] % num_blocks, stride, stg.nbytes() == num_blocks * stride)
        except Exception as e:  # noqa: BLE001
            _log("cow: diag failed %r", e)
        if mode == "sync":
            torch.cuda.synchronize()
        r = orig(kv_caches, num_blocks, kv_cache_block_copies)
        if mode == "sync":
            torch.cuda.synchronize()
            _log("cow: call #%d done", st["n"])
        return r

    mr.copy_kv_cache_blocks_inplace = copy_kv_cache_blocks_inplace

    # one line per step that adds a request or copies blocks: who is new, who is cached, with which blocks
    orig_exec = mr.GPUModelRunner.execute_model
    tr = {"step": 0, "mem": None}

    def execute_model(self, scheduler_output, *args, **kwargs):
        try:
            if not (kwargs.get("dummy_run") or (len(args) > 1 and args[1])):
                tr["step"] += 1
                so = scheduler_output
                # allocator activity at device level (cudaMalloc / cudaFree / out-of-memory retries): CPU-side counters
                ms = torch.cuda.memory_stats()
                key = (ms.get("num_alloc_retries", 0), ms.get("num_ooms", 0), ms.get("num_device_alloc", 0),
                       ms.get("num_device_free", 0))
                if key != tr["mem"]:
                    _log("mem: step %d retries=%d ooms=%d device_alloc=%d device_free=%d reserved=%d MiB "
                         "allocated=%d MiB peak=%d MiB (was %s)", tr["step"], *key,
                         ms.get("reserved_bytes.all.current", 0) >> 20, ms.get("allocated_bytes.all.current", 0) >> 20,
                         ms.get("allocated_bytes.all.peak", 0) >> 20, tr["mem"])
                    tr["mem"] = key
                if so.scheduled_new_reqs or so.kv_cache_block_copies:
                    sched = so.num_scheduled_tokens
                    new = [(r.req_id[-8:], r.num_computed_tokens, r.prompt_len, sched.get(r.req_id),
                            [(len(g), g[-2:]) for g in r.block_ids]) for r in so.scheduled_new_reqs]
                    c = so.scheduled_cached_reqs
                    cached = [(i[-8:], n, sched.get(i), b) for i, n, b in
                              zip(c.req_ids, c.num_computed_tokens, c.new_block_ids)]
                    _log("trace: step %d new=%s cached=%s copies=%s zero=%s", tr["step"], new, cached,
                         [tuple(x) for x in (so.kv_cache_block_copies or ())],
                         getattr(so, "new_block_ids_to_zero", None))
        except Exception as e:  # noqa: BLE001
            _log("trace: failed %r", e)
        return orig_exec(self, scheduler_output, *args, **kwargs)

    mr.GPUModelRunner.execute_model = execute_model

    if mode != "phase":
        return
    # AISC_COW_DIAG=phase: in a step that copies blocks (and the one after it) synchronize after every phase and
    # after every module of the forward pass, so the asynchronous fault is raised where it happens.
    # AISC_PHASE_MASK selects the synchronization points (bisect): 1 step start, 2 before update_requests,
    # 4 after update_requests (+ state readback), 8 input preparation, 16 every module, 32 post_update / step end.
    # AISC_PHASE_NEXT=0 limits it to the copy step itself.
    mask = int(os.environ.get("AISC_PHASE_MASK", "63"))
    span = 2 if os.environ.get("AISC_PHASE_NEXT", "1") == "1" else 1
    hot = {"on": False, "left": 0, "mods": 0}
    inner_exec = mr.GPUModelRunner.execute_model
    _log("phase: mask=%d span=%d", mask, span)

    def sync(tag, bit):
        if mask & bit:
            torch.cuda.synchronize()
            _log("phase: %s ok", tag)
        else:
            _log("phase: %s (no sync)", tag)

    def execute_model_hot(self, scheduler_output, *args, **kwargs):
        dummy = kwargs.get("dummy_run") or (len(args) > 1 and args[1])
        if not dummy:
            if scheduler_output.kv_cache_block_copies:
                hot["left"] = span
            hot["on"] = hot["left"] > 0
            if hot["on"]:
                hot["left"] -= 1
                hot["mods"] = 0
                sync("step %d start (copies=%d, tokens=%s)" % (tr["step"] + 1, len(scheduler_output.kv_cache_block_copies or ()),
                                                              dict(scheduler_output.num_scheduled_tokens)), 1)
        try:
            r = inner_exec(self, scheduler_output, *args, **kwargs)
            if hot["on"] and not dummy:
                sync("execute_model end (%d module syncs)" % hot["mods"], 32)
            return r
        finally:
            if not dummy:
                hot["on"] = False

    mr.GPUModelRunner.execute_model = execute_model_hot

    orig_upd = mr.GPUModelRunner.update_requests

    def update_requests(self, scheduler_output):
        if hot["on"]:
            sync("before update_requests (add_requests, staged writes done)", 2)
        r = orig_upd(self, scheduler_output)
        if hot["on"]:
            sync("update_requests (zeroing, copies)", 4)
        if hot["on"] and mask & 4:
            try:
                rs = self.req_states
                g = rs.num_computed_tokens.gpu.cpu().numpy()
                tl_ = rs.total_len.gpu.cpu().numpy()
                rows = []
                for rid in scheduler_output.num_scheduled_tokens:
                    i = rs.req_id_to_index.get(rid)
                    if i is not None:
                        rows.append((rid[-8:], i, int(rs.num_computed_tokens_np[i]), int(g[i]), int(tl_[i]),
                                     int(rs.prefill_len.np[i]), int(rs.prompt_len.np[i])))
                _log("phase: state (id, idx, nct_cpu, nct_gpu, total_len_gpu, prefill_len, prompt_len) = %s", rows)
            except Exception as e:  # noqa: BLE001
                _log("phase: state readback failed %r", e)
        return r

    mr.GPUModelRunner.update_requests = update_requests

    for name in ("prepare_prefill_inputs", "prepare_pos_seq_lens", "post_update", "post_update_num_computed_tokens"):
        f = getattr(mr, name, None)
        if f is None:
            continue

        def wrap(f=f, name=name):
            def g(*a, **k):
                r = f(*a, **k)
                if hot["on"]:
                    sync(name, 8 if name.startswith("prepare") else 32)
                return r
            return g
        setattr(mr, name, wrap())

    def hook(module, args, output):
        if hot["on"] and mask & 16:
            hot["mods"] += 1
            try:
                torch.cuda.synchronize()
            except Exception:
                _log("phase: FAULT surfaced after module %s (#%d in this step)", type(module).__name__, hot["mods"])
                raise

    torch.nn.modules.module.register_module_forward_hook(hook)


def _ec_sync():
    """AISC_EC_SYNC=log|1: vLLM returns cached device memory to the driver at run time (`empty_cache()` when the
    scratch workspace has to grow, when an extensible tensor cannot get a new chunk, ...) without waiting for the
    GPU, although kernels that were launched on the memory being returned can still be queued. `log` reports every
    call with its caller; `1` also synchronizes the device first, so nothing is in flight when memory is unmapped."""
    import sys

    import torch

    mode = os.environ.get("AISC_EC_SYNC", "1")
    st = {"n": 0}

    def wrap(orig, name):
        def empty_cache(*a, **k):
            live = torch.cuda.is_initialized()
            st["n"] += 1
            if live and (st["n"] <= 300 or st["n"] % 100 == 0):
                try:
                    fr = sys._getframe(1)
                    who = "%s:%d:%s" % (os.path.basename(fr.f_code.co_filename), fr.f_lineno, fr.f_code.co_name)
                    ms = torch.cuda.memory_stats()
                    _log("empty_cache #%d via %s from %s (sync=%s) reserved=%d MiB allocated=%d MiB device_free=%d",
                         st["n"], name, who, mode == "1", ms.get("reserved_bytes.all.current", 0) >> 20,
                         ms.get("allocated_bytes.all.current", 0) >> 20, ms.get("num_device_free", 0))
                except Exception as e:  # noqa: BLE001
                    _log("empty_cache: log failed %r", e)
            if live and mode == "1":
                torch.cuda.synchronize()
            return orig(*a, **k)
        return empty_cache

    torch.accelerator.empty_cache = wrap(torch.accelerator.empty_cache, "accelerator")
    torch.cuda.empty_cache = wrap(torch.cuda.empty_cache, "cuda")


def _uva_slots(n):
    """AISC_UVA_SLOTS=N (experiment): give every `UvaBufferPool` N pinned staging buffers instead of
    max(2, max_concurrent_batches) = 2, so a buffer is not rewritten until N later uses of its pool. Tests the
    "staging buffer rewritten before its queued GPU reader ran" family as a whole (within a step as well as across
    steps, including reallocation on growth)."""
    import vllm.v1.worker.gpu.buffer_utils as bu

    orig = bu.UvaBufferPool.__init__
    st = {"pools": 0}

    def __init__(self, size, dtype, max_concurrency=None):
        if max_concurrency is None:
            max_concurrency = bu._DEFAULT_MAX_CONCURRENCY
        orig(self, size, dtype, max(max_concurrency, n))
        st["pools"] += 1
        if st["pools"] in (1, 10, 50, 100):
            _log("uva_slots: %d pools created with %d buffers each (latest size=%s dtype=%s)", st["pools"],
                 self.max_concurrency, size, dtype)

    bu.UvaBufferPool.__init__ = __init__


def _nct_sync():
    """AISC_NCT_SYNC (diagnostic/experimental, default off): detect a running request whose num_computed_tokens
    the scheduler changed by anything other than "+ tokens scheduled last time".

    The model runner keeps num_computed_tokens twice: a numpy copy that `update_requests` overwrites from the
    scheduler every step, and a GPU tensor that is written only when the request is added and then advanced by the
    GPU itself (`post_update_num_computed_tokens`). The kernels that build the step's inputs (token ids read from
    the host-resident `all_token_ids`, positions) use the GPU tensor. If the two ever disagree for a request, the
    kernels read/write that request's rows at the wrong offsets. AISC_NCT_SYNC=1 logs every disagreement visible
    on the CPU side; AISC_NCT_SYNC=fix also re-stages the scheduler's value to the GPU tensor.
    """
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    mode = os.environ.get("AISC_NCT_SYNC", "0")
    orig_update = GPUModelRunner.update_requests
    st = {"last": {}, "n": 0, "steps": 0, "broken": False}

    def update_requests(self, scheduler_output):
        if st["broken"]:
            return orig_update(self, scheduler_output)
        fix = []
        try:
            st["steps"] += 1
            reqs = scheduler_output.scheduled_cached_reqs
            np_ = self.req_states.num_computed_tokens_np
            last = st["last"]
            for req_id, nct in zip(reqs.req_ids, reqs.num_computed_tokens):
                idx = self.req_states.req_id_to_index.get(req_id)
                if idx is None:
                    _log("nct: cached request %s is unknown to the runner (nct=%d)", req_id, nct)
                    continue
                exp = int(np_[idx]) + last.get(req_id, 0)
                if nct != exp:
                    st["n"] += 1
                    fix.append((idx, nct))
                    if st["n"] <= 50 or st["n"] % 100 == 0:
                        _log("nct: #%d step %d request %s idx %d: scheduler says %d, runner expected %d (had %d + %d "
                             "scheduled last); now scheduled %s; copies=%s", st["n"], st["steps"], req_id, idx, nct,
                             exp, int(np_[idx]), last.get(req_id, 0),
                             scheduler_output.num_scheduled_tokens.get(req_id),
                             len(scheduler_output.kv_cache_block_copies or ()))
            nxt = {}
            for req_id, n in scheduler_output.num_scheduled_tokens.items():
                nxt[req_id] = n
            for req_id in last:
                if req_id not in nxt and req_id in self.req_states.req_id_to_index:
                    nxt[req_id] = 0          # still alive, not scheduled this step
            st["last"] = nxt
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("nct: disabled after error %r", e)
        r = orig_update(self, scheduler_output)
        if fix and mode == "fix" and not st["broken"]:
            try:
                t = self.req_states.num_computed_tokens
                for idx, nct in fix:
                    t.stage_write_elem(idx, nct)
                t.apply_write()
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("nct: fix failed %r", e)
        return r

    GPUModelRunner.update_requests = update_requests


def _sched_time():
    """AISC_SCHED_TIME=1 (measurement, default off): CPU time the engine spends in Scheduler.schedule() and
    update_from_output() per step, including every scheduling patch above, against the step interval."""
    import time
    from vllm.v1.core.sched.scheduler import Scheduler

    st = {"n": 0, "s": 0.0, "u": 0.0, "t0": None, "run": 0, "wait": 0, "dec_only": 0, "s_dec": 0.0}
    orig_s, orig_u = Scheduler.schedule, Scheduler.update_from_output

    def schedule(self, *a, **kw):
        t = time.perf_counter()
        out = orig_s(self, *a, **kw)
        dt = time.perf_counter() - t
        st["n"] += 1
        st["s"] += dt
        st["run"] += len(self.running)
        st["wait"] += len(self.waiting)
        try:
            tok = out.num_scheduled_tokens
            if tok and max(tok.values()) <= 8:
                st["dec_only"] += 1
                st["s_dec"] += dt
        except Exception:  # noqa: BLE001
            pass
        if st["t0"] is None:
            st["t0"] = t
        if st["n"] % 2000 == 0:
            n = 2000.0
            _log("sched_time: %d steps: schedule %.2f ms/step (decode-only steps: %d, %.2f ms), update %.2f ms/step, "
                 "step interval %.1f ms, running %.1f, waiting %.1f", st["n"], st["s"] / n * 1e3, st["dec_only"],
                 st["s_dec"] / max(st["dec_only"], 1) * 1e3, st["u"] / n * 1e3, (t - st["t0"]) / n * 1e3,
                 st["run"] / n, st["wait"] / n)
            st.update(s=0.0, u=0.0, t0=t, run=0, wait=0, dec_only=0, s_dec=0.0)
        return out

    def update_from_output(self, *a, **kw):
        t = time.perf_counter()
        try:
            return orig_u(self, *a, **kw)
        finally:
            st["u"] += time.perf_counter() - t

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output


def register():
    global _done
    if _done:
        return
    _done = True
    if int(os.environ.get("AISC_UVA_SLOTS", "0")) > 2:
        try:
            _uva_slots(int(os.environ["AISC_UVA_SLOTS"]))
            _log("patch enabled: AISC_UVA_SLOTS=%s", os.environ["AISC_UVA_SLOTS"])
        except Exception as e:
            _log("AISC_UVA_SLOTS not applied: %r", e)
    if os.environ.get("AISC_NCT_SYNC", "0") != "0":
        try:
            _nct_sync()
            _log("patch enabled: AISC_NCT_SYNC=%s", os.environ.get("AISC_NCT_SYNC"))
        except Exception as e:
            _log("AISC_NCT_SYNC not applied: %r", e)
    if os.environ.get("AISC_COW_DIAG", "0") != "0":
        try:
            _cow_diag()
            _log("patch enabled: AISC_COW_DIAG=%s", os.environ.get("AISC_COW_DIAG"))
        except Exception as e:
            _log("AISC_COW_DIAG not applied: %r", e)
    if os.environ.get("AISC_EC_SYNC", "0") != "0":
        try:
            _ec_sync()
            _log("patch enabled: AISC_EC_SYNC=%s", os.environ.get("AISC_EC_SYNC"))
        except Exception as e:
            _log("AISC_EC_SYNC not applied: %r", e)
    if os.environ.get("AISC_SLOT_GUARD", "0") != "0":
        try:
            _slot_guard()
            _log("patch enabled: AISC_SLOT_GUARD=%s", os.environ.get("AISC_SLOT_GUARD", "1"))
        except Exception as e:
            _log("AISC_SLOT_GUARD not applied: %r", e)
    if (os.environ.get("AISC_XFER_CHECK", "0") != "0" or os.environ.get("AISC_XFER_STREAM_ORDER", "0") == "1"
            or os.environ.get("AISC_XFER_MODE", "batch") != "batch"):
        try:
            _xfer_check()
            _log("patch enabled: AISC_XFER_CHECK")
        except Exception as e:
            _log("AISC_XFER_CHECK not applied: %r", e)
    if os.environ.get("AISC_EMBED_UVA") == "1":
        _embed_uva()
        _log("patch enabled: AISC_EMBED_UVA")
    if os.environ.get("AISC_FORCE_PSI") == "1":
        _force_psi()
        _log("patch enabled: AISC_FORCE_PSI")
    if os.environ.get("AISC_TPOT_GUARD") == "1":  # scheduling only: hold prefill while a decoding request's TPOT has no room
        from . import tpotguard
        tpotguard.enable(_log)
    try:  # scheduling only: room for parked host-store loads (a stall found 2026-12-18)
        from . import loadroom
        if loadroom.enable(_log):
            _log("patch enabled: AISC_LOAD_ROOM=%s", os.environ.get("AISC_LOAD_ROOM", "8"))
    except Exception as e:  # noqa: BLE001
        _log("AISC_LOAD_ROOM not applied: %r", e)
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
    if int(os.environ.get("AISC_FIRST_CHUNK", "0") or 0) > 1:  # first K tokens in one chunk (allowed by the organizers)
        from . import firstchunk
        firstchunk.enable(_log)
    if os.environ.get("AISC_TOK_REUSE") == "1":
        from . import tokreuse
        tokreuse.enable()
        _log("patch enabled: AISC_TOK_REUSE")
    if float(os.environ.get("AISC_PRUNE", "0") or 0) > 0:  # after tokreuse: the selected text is what gets tokenized
        from . import prune
        prune.enable(_log)
        if float(os.environ.get("AISC_RECHECK", "0") or 0) > 0:  # near-tie answers: second look with the full prompt
            from . import recheck
            recheck.enable(_log)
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
    if int(os.environ.get("AISC_FILL", "0") or 0) > 0 and os.environ.get("AISC_DCE") == "1":  # late-layer fill (cand61)
        from . import latefill
        latefill.enable()
        _log("patch enabled: AISC_FILL (late-layer fill; S=%s, head %s)", os.environ.get("AISC_FILL"), os.environ.get("AISC_FILL_HEAD", "2304"))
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
    if int(os.environ.get("AISC_MIX", "0") or 0) > 0 or os.environ.get("AISC_MIX_LOG"):  # experimental (scheduling only)
        from . import mixstep
        mixstep.enable(_log)
    if os.environ.get("AISC_CPUATTN", "") in ("verify", "on"):  # experimental: decode rows attend on the CPU
        try:
            from . import cpuattn
            cpuattn.enable(_log)
        except Exception as e:  # noqa: BLE001
            _log("AISC_CPUATTN not applied: %r", e)
    if os.environ.get("AISC_SCHED_TIME") == "1":  # measurement only; last, so that it times every scheduling patch
        try:
            _sched_time()
            _log("patch enabled: AISC_SCHED_TIME")
        except Exception as e:  # noqa: BLE001
            _log("AISC_SCHED_TIME not applied: %r", e)
