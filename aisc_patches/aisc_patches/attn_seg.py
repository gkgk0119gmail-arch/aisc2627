"""AISC_ATTN_BF16=1 — exact long-context prefill attention without in-kernel FP8 conversion.

vLLM's FlashInfer prefill kernel reads the FP8 KV cache and converts every K/V tile to BF16 inside the kernel, once
per query tile (34+ times per chunk for each key). On Ampere that conversion is integer/ALU work competing with
the tensor-core work. Here the request's FP8 pages are dequantized once per layer and chunk into a small BF16
scratch buffer, segment by segment, the stock FlashInfer BF16 kernel runs on each segment (returning the
log-sum-exp), and the segments are merged with FlashInfer's own merge_state. The values that enter the attention are
exactly the FP8 cache contents, so the result equals the stock path up to floating-point summation order.

Applies only to a step with exactly one prefilling request of >= AISC_ATTN_MIN_Q query tokens and a context of
>= AISC_ATTN_MIN_CTX tokens; decodes, short prefills and everything else use the stock path. Any Python error
disables the path for good (stock path from then on). AISC_ATTN_VERIFY=1 runs both paths and logs the difference.
"""
import os
import sys
import time


def _log(msg, *args):
    print("[aisc] " + (msg % args if args else msg), file=sys.stderr, flush=True)


def lab_mode():
    from . import lab_mode as f
    return f()


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_dequant(k_src, v_src, idx_ptr, lut_ptr, k_dst, v_dst, sp, sh, st,
                       KVH: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr):
        # one program per (segment page, kv head): FP8 bytes [.., PAGE, D] -> BF16 rows of the NHD scratch
        p = tl.program_id(0)
        h = tl.program_id(1)
        page_id = tl.load(idx_ptr + p).to(tl.int64)
        t = tl.arange(0, PAGE)[:, None]
        d = tl.arange(0, D)[None, :]
        src = page_id * sp + h * sh + t * st + d
        dst = ((p * PAGE + t) * KVH + h) * D + d
        tl.store(k_dst + dst, tl.load(lut_ptr + tl.load(k_src + src).to(tl.int32)))
        tl.store(v_dst + dst, tl.load(lut_ptr + tl.load(v_src + src).to(tl.int32)))

    @triton.jit
    def merge(acc_ptr, s_ptr, o_ptr, s2_ptr, H: tl.constexpr, D: tl.constexpr, FIRST: tl.constexpr):
        # one program per (query row, head): acc (fp32) <- merge(acc, o) with log2-sum-exp weights s, s2
        i = tl.program_id(0)
        h = tl.program_id(1)
        d = tl.arange(0, D)
        o = tl.load(o_ptr + (i * H + h) * D + d).to(tl.float32)
        s2 = tl.load(s2_ptr + i * H + h)
        if FIRST:
            tl.store(acc_ptr + (i * H + h) * D + d, o)
            tl.store(s_ptr + i * H + h, s2)
        else:
            s1 = tl.load(s_ptr + i * H + h)
            m = tl.maximum(s1, s2)
            a = tl.exp2(s1 - m)
            b = tl.exp2(s2 - m)
            acc = tl.load(acc_ptr + (i * H + h) * D + d)
            tl.store(acc_ptr + (i * H + h) * D + d, (acc * a + o * b) / (a + b))
            tl.store(s_ptr + i * H + h, m + tl.log2(a + b))

    return gather_dequant, merge


def enable():
    import flashinfer
    import torch
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from vllm.v1.attention.backends import flashinfer as fi

    SEG = int(os.environ.get("AISC_ATTN_SEG", "32768")) // 64 * 64       # tokens per dequantized segment
    MIN_CTX = int(os.environ.get("AISC_ATTN_MIN_CTX", "16384"))
    MIN_Q = int(os.environ.get("AISC_ATTN_MIN_Q", "1088"))
    MAX_Q = int(os.environ.get("AISC_ATTN_MAX_Q", "2304"))
    VERIFY = os.environ.get("AISC_ATTN_VERIFY") == "1"
    st = {"broken": False, "res": None, "uses": 0, "verified": 0}

    class Res:  # scratch buffers and the two planned BF16 kernels (created once, on first use)
        def __init__(self, dev, dtype, H, KVH, D):
            cap = (SEG + MAX_Q + 128) // 64 * 64
            self.cap = cap
            self.kbuf = torch.empty(cap, KVH, D, device=dev, dtype=dtype)
            self.vbuf = torch.empty(cap, KVH, D, device=dev, dtype=dtype)
            self.kpages = self.kbuf.view(cap // 64, 64, KVH, D)   # the same scratch seen as NHD pages
            self.vpages = self.vbuf.view(cap // 64, 64, KVH, D)
            self.lut = torch.arange(256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).to(dtype)  # byte -> value
            self.s_acc = torch.empty(MAX_Q, H, device=dev, dtype=torch.float32)
            self.gather, self.merge = _kernels()
            self.o_tmp = torch.empty(MAX_Q, H, D, device=dev, dtype=dtype)
            self.acc = torch.empty(MAX_Q, H, D, device=dev, dtype=torch.float32)   # merged in fp32, rounded once
            ws = int(os.environ.get("AISC_ATTN_WS_MB", "16")) << 20
            # the paged BF16 kernel on trivially-indexed scratch pages is ~10 % faster than the ragged one
            self.w_full = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.w_last = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.pages = torch.arange(cap // 64 + 1, dtype=torch.int32, device=dev)
            self.full_key = None

    class Proxy(BatchPrefillWithPagedKVCacheWrapper):
        """Stands in for the planned paged wrapper during one step (same attributes), overriding run()."""

        def run(self, q, kv, *args, **kw):
            real, info = self._aisc_real, self._aisc_info
            if st["broken"] or args or kw.get("kv_cache_sf") is not None or any(
                    kw.get(n) not in (None, 1.0) for n in ("q_scale", "k_scale", "v_scale")):
                return real.run(q, kv, *args, **kw)
            out = kw.get("out")
            if VERIFY:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            try:
                o = _seg_attention(q, kv, info)
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("attn_bf16: disabled after error %r; using the stock kernel", e)
                return real.run(q, kv, *args, **kw)
            if VERIFY:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                ref = real.run(q, kv, *args, **{**kw, "out": None})
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                d = (o.float() - ref.float().view_as(o)).norm() / ref.float().norm().clamp_min(1e-9)
                st["verified"] += 1
                if st["verified"] % 9 == 1:
                    _log("attn_bf16 verify: L=%d Q=%d segs=%d rel diff %.2e | ours %.1f ms, stock %.1f ms (%.2fx)", info["L"],
                         q.shape[0], len(info["segs"]), d.item(), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t1) / (t1 - t0))
                    tm = st.get("tm")
                    if tm:
                        _log("   cumulative: dequant %.2f s, kernels %.2f s, merge %.2f s", *tm)
            if out is None:
                return o.to(q.dtype)
            out.copy_(o.view_as(out))
            return out

    def _seg_attention(q, kv, info):
        k_cache, v_cache = kv
        R = st["res"]
        Q = q.shape[0]
        idx, page, hnd = info["idx"], info["page"], info["hnd"]
        KVH, D = R.kbuf.shape[1], R.kbuf.shape[2]
        tm = st.setdefault("tm", [0.0, 0.0, 0.0]) if VERIFY else None

        def tick(i, t):
            if tm is None:
                return 0.0
            torch.cuda.synchronize()
            now = time.perf_counter()
            if i >= 0:
                tm[i] += now - t
            return now

        H = q.shape[1]
        nseg = len(info["segs"])
        k8, v8 = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
        sp, sh, st_ = k8.stride(0), k8.stride(1 if hnd else 2), k8.stride(2 if hnd else 1)
        for i, (p0, p1, n, last) in enumerate(info["segs"]):
            t = tick(-1, 0)
            R.gather[(p1 - p0, KVH)](k8, v8, idx[p0:p1], R.lut, R.kbuf, R.vbuf, sp, sh, st_, KVH=KVH, PAGE=page, D=D)   # FP8 -> BF16, once
            t = tick(0, t)
            w = R.w_last if last else R.w_full
            if nseg == 1:
                return w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q])
            o2, s2 = w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q], return_lse=True)     # lse is log2
            if tm is not None:
                t_prev = t
            t = tick(1, t)
            if tm is not None and st["verified"] % 45 == 0:
                _log("   seg %d: n=%d causal=%s kernel %.1f ms", i, n, last, (t - t_prev) * 1e3)
            R.merge[(Q, H)](R.acc, R.s_acc, o2, s2, H=H, D=D, FIRST=(i == 0))             # exact merge in fp32
            t = tick(2, t)
        return R.acc[:Q]

    def _warmup(R, H, KVH, D, dtype, sm_scale):
        dev = R.kbuf.device
        Q, np_ = 128, 4
        q = torch.zeros(Q, H, D, device=dev, dtype=dtype)
        src = torch.zeros(np_, KVH, 64, 2 * D, device=dev, dtype=torch.uint8)
        k8, v8 = src.split(D, dim=-1)
        R.gather[(np_, KVH)](k8, v8, R.pages[:np_], R.lut, R.kbuf, R.vbuf, k8.stride(0), k8.stride(1), k8.stride(2),
                             KVH=KVH, PAGE=64, D=D)
        common = dict(num_qo_heads=H, num_kv_heads=KVH, head_dim_qk=D, page_size=64, sm_scale=sm_scale,
                      q_data_type=dtype, kv_data_type=dtype)
        qo = torch.tensor([0, Q], dtype=torch.int32)
        for i, (w, causal) in enumerate(((R.w_full, False), (R.w_last, True))):
            w.plan(qo, torch.tensor([0, np_], dtype=torch.int32), R.pages[:np_], torch.tensor([64], dtype=torch.int32),
                   causal=causal, **common)
            w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q])
            o2, s2 = w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q], return_lse=True)
            R.merge[(Q, H)](R.acc, R.s_acc, o2, s2, H=H, D=D, FIRST=(i == 0))
        torch.cuda.synchronize()
        R.full_key = None

    orig_init = fi.FlashInferMetadataBuilder.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            if (st["res"] is None and not st["broken"] and self.page_size == 64
                    and getattr(self, "cache_dtype", None) in ("fp8", "fp8_e4m3")):
                t0 = time.perf_counter()
                R = Res(self.device, self.q_data_type_prefill, self.num_qo_heads, self.num_kv_heads, self.head_dim)
                _warmup(R, self.num_qo_heads, self.num_kv_heads, self.head_dim, self.q_data_type_prefill, self.sm_scale)
                R.dims = (self.num_qo_heads, self.num_kv_heads, self.head_dim)
                st["res"] = R
                _log("attn_bf16: ready (scratch %.0f MiB, segment %d tokens, warm-up %.1f s)",
                     (2 * R.kbuf.numel() * 2 + R.o_tmp.numel() * 6) / 2**20, SEG, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("attn_bf16: disabled, warm-up failed: %r", e)

    fi.FlashInferMetadataBuilder.__init__ = init
    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        md = orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        if st["broken"]:
            return md
        m = lab_mode()
        if m is not None and "bf16" not in m:
            return md
        try:
            p = md.prefill
            if (md.num_prefills != 1 or not md.causal or not isinstance(p, fi.FIPrefill)
                    or type(p.wrapper) is not BatchPrefillWithPagedKVCacheWrapper
                    or not (MIN_Q <= md.num_prefill_tokens <= MAX_Q)):
                return md
            real = p.wrapper
            if real._window_left != -1 or (real._logits_soft_cap or 0.0) != 0.0:
                return md
            r = common_attn_metadata.num_reqs - 1                        # prefills are at the back of the batch
            page = self.page_size
            npages = int(self.paged_kv_indptr.np[r + 1] - self.paged_kv_indptr.np[r])
            L = (npages - 1) * page + int(self.paged_kv_last_page_len.np[r])
            Q = md.num_prefill_tokens
            if L < MIN_CTX or page != 64 or self.cache_dtype not in ("fp8", "fp8_e4m3") or L < Q:
                return md
            R = st["res"]
            if R is None or R.dims != (self.num_qo_heads, self.num_kv_heads, self.head_dim):
                return md
            sp = SEG // page
            tail = (Q + page - 1) // page + 1                            # the last segment must hold the whole chunk
            segs, p0 = [], 0
            while npages - p0 > sp + tail:
                segs.append((p0, p0 + sp, sp * page, False))
                p0 += sp
            n_last = L - p0 * page
            if (npages - p0) * page > R.cap or n_last < Q:
                return md
            segs.append((p0, npages, n_last, True))
            H, KVH, D = self.num_qo_heads, self.num_kv_heads, self.head_dim
            qo = torch.tensor([0, Q], dtype=torch.int32)
            common = dict(num_qo_heads=H, num_kv_heads=KVH, head_dim_qk=D, page_size=page, sm_scale=self.sm_scale,
                          q_data_type=self.q_data_type_prefill, kv_data_type=self.q_data_type_prefill)
            if len(segs) > 1 and R.full_key != Q:
                R.w_full.plan(qo, torch.tensor([0, sp], dtype=torch.int32), R.pages[:sp],
                              torch.tensor([page], dtype=torch.int32), causal=False, **common)
                R.full_key = Q
            np_last = npages - p0
            R.w_last.plan(qo, torch.tensor([0, np_last], dtype=torch.int32), R.pages[:np_last],
                          torch.tensor([n_last - (np_last - 1) * page], dtype=torch.int32), causal=True, **common)
            proxy = object.__new__(Proxy)
            proxy.__dict__.update(real.__dict__)
            proxy._aisc_real = real
            proxy._aisc_info = dict(idx=common_attn_metadata.block_table_tensor[r, :npages].contiguous(), page=page, L=L, segs=segs,
                                    hnd=fi.get_flashinfer_layout_string(md.kv_cache_layout) == "HND")
            md.prefill = fi.FIPrefill(wrapper=proxy)
            st["uses"] += 1
            if st["uses"] in (1, 100, 1000, 10000):
                _log("attn_bf16: active (step #%d, L=%d, Q=%d, %d segments)", st["uses"], L, Q, len(segs))
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("attn_bf16: disabled after build error %r; using the stock kernel", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
