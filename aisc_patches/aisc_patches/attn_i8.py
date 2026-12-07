"""AISC_ATTN_I8=1 — EXPERIMENTAL (not shipped): INT8 tensor-core attention for far-from-the-end prefill chunks.

Weights stay BF16 and the KV cache keeps every token (FP8, as before). Only the run-time activations inside the
attention of a long prefill chunk are quantized on the fly:
  Q   int8, one scale per (token, head)
  K   int8, centred per kv head (softmax is invariant to a constant key offset), one scale per token
  P   int8 in [0, 127], one scale per (query row, key block); the rounded-away mass is re-added times the block-mean V
  V   int8, one scale per (key block, channel)
The context is processed in segments (transient int8 scratch built from the FP8 pages once per layer and chunk) and
the segments are merged exactly by log-sum-exp in fp32.

Applies only to a step with one prefilling request whose chunk ends >= AISC_I8_MARGIN tokens before the end of the
prompt (needs AISC_DCE=1 for that information); the last chunks, decodes and everything else use the exact path.
AISC_I8_VERIFY=1 also runs the stock kernel and logs the difference. Any error disables the path for good.
"""
import os
import time

from . import _log, lab_mode


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def quant_q(q_ptr, q8_ptr, sq_ptr, NQ, scale, H: tl.constexpr, D: tl.constexpr):
        # one program per (query row, head): q [NQ, H, D] -> q8 [H, NQ, D] int8, sq [H, NQ] (softmax scale folded in)
        i = tl.program_id(0)
        h = tl.program_id(1)
        d = tl.arange(0, D)
        q = tl.load(q_ptr + (i * H + h) * D + d).to(tl.float32)
        s = tl.maximum(tl.max(tl.abs(q), 0), 1e-8) / 127.0
        tl.store(q8_ptr + (h * NQ + i) * D + d, tl.floor(q / s + 0.5).to(tl.int8))
        tl.store(sq_ptr + h * NQ + i, s * scale)

    @triton.jit
    def quant_kv(k_src, v_src, idx_ptr, lut_ptr, c_ptr, k8_ptr, sk_ptr, v8_ptr, sv_ptr, vm_ptr, n, KS, NB, sp, sh, st,
                 PAGE: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
        # one program per (key block of BN tokens, kv head): FP8 bytes of the paged cache -> int8 K / V of the segment
        b = tl.program_id(0)
        g = tl.program_id(1)
        tok = b * BN + tl.arange(0, BN)
        valid = tok < n
        page = tl.load(idx_ptr + tok // PAGE, mask=valid, other=0).to(tl.int64)
        off = page * sp + g * sh + (tok % PAGE) * st
        d = tl.arange(0, D)
        m2 = valid[:, None] & (d[None, :] < D)
        kf = tl.load(lut_ptr + tl.load(k_src + off[:, None] + d[None, :], mask=m2, other=0).to(tl.int32))
        kf = tl.where(m2, kf - tl.load(c_ptr + g * D + d)[None, :], 0.0)
        s = tl.maximum(tl.max(tl.abs(kf), 1), 1e-8) / 127.0
        dst = (g * KS + tok)[:, None] * D + d[None, :]
        tl.store(k8_ptr + dst, tl.floor(kf / s[:, None] + 0.5).to(tl.int8), mask=m2)
        tl.store(sk_ptr + g * KS + tok, s, mask=valid)
        vf = tl.load(lut_ptr + tl.load(v_src + off[:, None] + d[None, :], mask=m2, other=0).to(tl.int32))
        vf = tl.where(m2, vf, 0.0)
        sv = tl.maximum(tl.max(tl.abs(vf), 0), 1e-8) / 127.0
        tl.store(v8_ptr + dst, tl.floor(vf / sv[None, :] + 0.5).to(tl.int8), mask=m2)
        cnt = tl.maximum(tl.minimum(n - b * BN, BN), 1).to(tl.float32)
        tl.store(sv_ptr + (g * NB + b) * D + d, sv)
        tl.store(vm_ptr + (g * NB + b) * D + d, tl.sum(vf, 0) / cnt)

    @triton.jit
    def attn(q_ptr, sq_ptr, k_ptr, sk_ptr, v_ptr, sv_ptr, vm_ptr, o_ptr, lse_ptr, L, q_start, NQ, KS, NB,
             H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        # one program per (query tile, head); keys 0..L-1 of this segment, query row r sits at key position q_start + r
        tile = tl.program_id(0)
        h = tl.program_id(1)
        g = h // G
        rows = tile * BM + tl.arange(0, BM)
        rmask = rows < NQ
        dd = tl.arange(0, D)
        q = tl.load(q_ptr + (h * NQ + rows[:, None]) * D + dd[None, :], mask=rmask[:, None], other=0)
        sq = tl.load(sq_ptr + h * NQ + rows, mask=rmask, other=0.0)
        qpos = q_start + rows
        m = tl.full([BM], -1e30, dtype=tl.float32)
        l = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        hi = tl.minimum(q_start + (tile + 1) * BM, L)
        kbase = k_ptr + g * KS * D
        vbase = v_ptr + g * KS * D
        for j0 in range(0, hi, BN):
            cols = j0 + tl.arange(0, BN)
            cmask = cols < L
            k = tl.load(kbase + cols[None, :] * D + dd[:, None], mask=cmask[None, :], other=0)
            sk = tl.load(sk_ptr + g * KS + cols, mask=cmask, other=0.0)
            s = tl.dot(q, k).to(tl.float32) * (sq[:, None] * sk[None, :])
            s = tl.where((cols[None, :] <= qpos[:, None]) & cmask[None, :], s, -1e30)
            m_new = tl.maximum(m, tl.max(s, 1))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new[:, None])
            psum = tl.sum(p, 1)
            l = l * alpha + psum
            acc = acc * alpha[:, None]
            v = tl.load(vbase + cols[:, None] * D + dd[None, :], mask=cmask[:, None], other=0)
            pmax = tl.maximum(tl.max(p, 1), 1e-30)
            p8 = (p * (127.0 / pmax)[:, None] + 0.5).to(tl.int8)
            lost = psum - tl.sum(p8.to(tl.float32), 1) * (pmax / 127.0)
            blk = j0 // BN
            sv = tl.load(sv_ptr + (g * NB + blk) * D + dd)
            vm = tl.load(vm_ptr + (g * NB + blk) * D + dd)
            acc += tl.dot(p8, v).to(tl.float32) * (pmax / 127.0)[:, None] * sv[None, :] + lost[:, None] * vm[None, :]
            m = m_new
        o = acc / tl.maximum(l, 1e-30)[:, None]
        tl.store(o_ptr + (rows[:, None] * H + h) * D + dd[None, :], o, mask=rmask[:, None])
        tl.store(lse_ptr + rows * H + h, m + tl.log(tl.maximum(l, 1e-30)), mask=rmask)

    @triton.jit
    def merge(acc_ptr, s_ptr, o_ptr, s2_ptr, H: tl.constexpr, D: tl.constexpr, FIRST: tl.constexpr):
        # one program per (query row, head): acc <- merge(acc, o) with natural-log-sum-exp weights
        i = tl.program_id(0)
        h = tl.program_id(1)
        d = tl.arange(0, D)
        o = tl.load(o_ptr + (i * H + h) * D + d)
        s2 = tl.load(s2_ptr + i * H + h)
        if FIRST:
            tl.store(acc_ptr + (i * H + h) * D + d, o)
            tl.store(s_ptr + i * H + h, s2)
        else:
            s1 = tl.load(s_ptr + i * H + h)
            m = tl.maximum(s1, s2)
            a = tl.exp(s1 - m)
            b = tl.exp(s2 - m)
            acc = tl.load(acc_ptr + (i * H + h) * D + d)
            tl.store(acc_ptr + (i * H + h) * D + d, (acc * a + o * b) / (a + b))
            tl.store(s_ptr + i * H + h, m + tl.log(a + b))

    return quant_q, quant_kv, attn, merge


def enable():
    import torch
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from vllm.v1.attention.backends import flashinfer as fi

    from . import dce

    BM, BN = 64, int(os.environ.get("AISC_I8_BN", "128"))
    SEG = int(os.environ.get("AISC_I8_SEG", "32768")) // BN * BN        # tokens per transient int8 segment
    MIN_CTX = int(os.environ.get("AISC_I8_MIN_CTX", "16384"))
    MIN_Q = int(os.environ.get("AISC_I8_MIN_Q", "1088"))
    MAX_Q = int(os.environ.get("AISC_I8_MAX_Q", "2304"))
    MARGIN = int(os.environ.get("AISC_I8_MARGIN", "4096"))             # chunks nearer to the prompt end stay exact
    WARPS = int(os.environ.get("AISC_I8_WARPS", "8"))
    NSAMP = 8                                                           # pages sampled for the key centre
    VERIFY = os.environ.get("AISC_I8_VERIFY") == "1"
    st = {"broken": False, "res": None, "uses": 0, "verified": 0, "tm": [0.0, 0.0, 0.0], "stage": [0.0, 0.0, 0.0]}

    class Res:
        def __init__(self, dev, H, KVH, D):
            self.H, self.KVH, self.D = H, KVH, D
            self.cap = cap = ((SEG + MAX_Q + 2 * BN) // BN + 1) * BN
            self.nb = nb = cap // BN + 1
            self.k8 = torch.zeros(KVH, cap, D, device=dev, dtype=torch.int8)
            self.v8 = torch.zeros(KVH, cap, D, device=dev, dtype=torch.int8)
            self.sk = torch.zeros(KVH, cap, device=dev, dtype=torch.float32)
            self.sv = torch.zeros(KVH, nb, D, device=dev, dtype=torch.float32)
            self.vm = torch.zeros(KVH, nb, D, device=dev, dtype=torch.float32)
            self.c = torch.zeros(KVH, D, device=dev, dtype=torch.float32)
            self.q8 = torch.zeros(H, MAX_Q, D, device=dev, dtype=torch.int8)
            self.sq = torch.zeros(H, MAX_Q, device=dev, dtype=torch.float32)
            self.o = torch.zeros(MAX_Q, H, D, device=dev, dtype=torch.float32)
            self.acc = torch.zeros(MAX_Q, H, D, device=dev, dtype=torch.float32)
            self.lse = torch.zeros(MAX_Q, H, device=dev, dtype=torch.float32)
            self.s_acc = torch.zeros(MAX_Q, H, device=dev, dtype=torch.float32)
            self.lut = torch.arange(256, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).to(torch.float32)
            self.quant_q, self.quant_kv, self.attn, self.merge = _kernels()

        def mib(self):
            return sum(t.numel() * t.element_size() for t in vars(self).values() if isinstance(t, torch.Tensor)) / 2**20

    def _attention(R, q, k8u, v8u, idx, n_tot, segs, hnd, sm_scale):
        """q [Q, H, D]; k8u / v8u: uint8 views of the FP8 cache halves; idx: the request's pages; returns fp32 [Q, H, D]."""
        Q, H, KVH, D = q.shape[0], R.H, R.KVH, R.D
        if not q.is_contiguous():
            q = q.contiguous()
        sp, sh, st_ = k8u.stride(0), k8u.stride(1 if hnd else 2), k8u.stride(2 if hnd else 1)
        # key centre: mean of a few pages spread over the context (any constant is exact; this one keeps int8 precise)
        samp = idx[torch.linspace(0, idx.numel() - 1, NSAMP, device=idx.device).long()].long()
        kk = R.lut[k8u[samp].long()]
        R.c.copy_(kk.mean(dim=(0, 1) if not hnd else (0, 2)))
        R.quant_q[(Q, H)](q, R.q8, R.sq, Q, sm_scale, H=H, D=D)
        def tick(j, t):                                                  # VERIFY only: per-stage wall time
            if not VERIFY:
                return 0.0
            torch.cuda.synchronize()
            now = time.perf_counter()
            if j >= 0:
                st["stage"][j] += now - t
            return now

        t = tick(-1, 0)
        for i, (p0, p1, n, last) in enumerate(segs):
            nblk = (n + BN - 1) // BN
            R.quant_kv[(nblk, KVH)](k8u, v8u, idx[p0:p1], R.lut, R.c, R.k8, R.sk, R.v8, R.sv, R.vm, n, R.cap, R.nb,
                                    sp, sh, st_, PAGE=64, D=D, BN=BN)
            t = tick(0, t)
            q_start = n - Q if last else n                               # earlier segments: every key is visible
            R.attn[((Q + BM - 1) // BM, H)](R.q8, R.sq, R.k8, R.sk, R.v8, R.sv, R.vm, R.o, R.lse, n, q_start, Q,
                                             R.cap, R.nb, H=H, G=H // KVH, D=D, BM=BM, BN=BN, num_warps=WARPS, num_stages=2)
            t = tick(1, t)
            if len(segs) == 1:
                return R.o[:Q]
            R.merge[(Q, H)](R.acc, R.s_acc, R.o, R.lse, H=H, D=D, FIRST=(i == 0))
            t = tick(2, t)
        return R.acc[:Q]

    class Proxy(BatchPrefillWithPagedKVCacheWrapper):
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
                k_cache, v_cache = kv
                o = _attention(st["res"], q, k_cache.view(torch.uint8), v_cache.view(torch.uint8), info["idx"],
                               info["L"], info["segs"], info["hnd"], info["scale"])
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("attn_i8: disabled after error %r; using the exact kernel", e)
                return real.run(q, kv, *args, **kw)
            if VERIFY:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                ref = real.run(q, kv, *args, **{**kw, "out": None}).float().view_as(o)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                d = (o - ref).norm() / ref.norm().clamp_min(1e-9)
                worst = ((o - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-9)).mean(0).max()
                st["verified"] += 1
                st["tm"][0] += t1 - t0
                st["tm"][1] += t2 - t1
                if st["verified"] % 40 == 1:
                    _log("attn_i8 verify #%d: L=%d Q=%d segs=%d rel diff %.2e (worst head, mean over rows %.2e) | i8 %.1f ms,"
                         " stock %.1f ms | cumulative %.2fx", st["verified"], info["L"], q.shape[0], len(info["segs"]),
                         d.item(), worst.item(), (t1 - t0) * 1e3, (t2 - t1) * 1e3, st["tm"][1] / st["tm"][0])
                    _log("   cumulative stages: quantize %.2f s, attention %.2f s, merge %.2f s | stock %.2f s", *st["stage"],
                         st["tm"][1])
            if out is None:
                return o.to(q.dtype)
            out.copy_(o.view_as(out))
            return out

    def _warmup(R, dtype, sm_scale):
        dev = R.k8.device
        Q, np_ = 128, 8
        q = torch.zeros(Q, R.H, R.D, device=dev, dtype=dtype)
        src = torch.zeros(np_, R.KVH, 64, 2 * R.D, device=dev, dtype=torch.uint8)
        k8u, v8u = src.split(R.D, dim=-1)
        idx = torch.arange(np_, dtype=torch.int32, device=dev)
        _attention(R, q, k8u, v8u, idx, np_ * 64, [(0, 4, 256, False), (4, 8, 256, True)], True, sm_scale)
        torch.cuda.synchronize()

    orig_init = fi.FlashInferMetadataBuilder.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            if (st["res"] is None and not st["broken"] and self.page_size == 64
                    and getattr(self, "cache_dtype", None) in ("fp8", "fp8_e4m3")):
                t0 = time.perf_counter()
                R = Res(self.device, self.num_qo_heads, self.num_kv_heads, self.head_dim)
                _warmup(R, self.q_data_type_prefill, self.sm_scale)
                st["res"] = R
                _log("attn_i8: ready (scratch %.0f MiB, segment %d tokens, key block %d, warm-up %.1f s)", R.mib(), SEG, BN,
                     time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("attn_i8: disabled, warm-up failed: %r", e)

    fi.FlashInferMetadataBuilder.__init__ = init
    orig_build = fi.FlashInferMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *a, **kw):
        md = orig_build(self, common_prefix_len, common_attn_metadata, *a, **kw)
        if st["broken"] or st["res"] is None:
            return md
        m = lab_mode()
        if m is not None and "i8" not in m:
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
            R = st["res"]
            if (R.H, R.KVH, R.D) != (self.num_qo_heads, self.num_kv_heads, self.head_dim):
                return md
            r = common_attn_metadata.num_reqs - 1                        # prefills are at the back of the batch
            page = self.page_size
            npages = int(self.paged_kv_indptr.np[r + 1] - self.paged_kv_indptr.np[r])
            L = (npages - 1) * page + int(self.paged_kv_last_page_len.np[r])
            Q = md.num_prefill_tokens
            if L < MIN_CTX or page != 64 or self.cache_dtype not in ("fp8", "fp8_e4m3") or L < Q:
                return md
            if dce.REMAINING.get(L, 0) < MARGIN:                         # near the end of the prompt (or unknown): exact
                return md
            sp = SEG // page
            tail = (Q + page - 1) // page + 2                            # the last segment must hold the whole chunk
            segs, p0 = [], 0
            while npages - p0 > sp + tail:
                segs.append((p0, p0 + sp, sp * page, False))
                p0 += sp
            n_last = L - p0 * page
            if n_last > R.cap - BN or n_last < Q:
                return md
            segs.append((p0, npages, n_last, True))
            proxy = object.__new__(Proxy)
            proxy.__dict__.update(real.__dict__)
            proxy._aisc_real = real
            proxy._aisc_info = dict(idx=common_attn_metadata.block_table_tensor[r, :npages].contiguous(), L=L, segs=segs,
                                    hnd=fi.get_flashinfer_layout_string(md.kv_cache_layout) == "HND",
                                    scale=float(self.sm_scale))
            md.prefill = fi.FIPrefill(wrapper=proxy)
            st["uses"] += 1
            if st["uses"] in (1, 100, 1000, 10000):
                _log("attn_i8: active (step #%d, L=%d, Q=%d, %d segments)", st["uses"], L, Q, len(segs))
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("attn_i8: disabled after build error %r; using the exact kernel", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
