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

AISC_ATTN_WIN=W (0 = off, the exact path above) — windowed prefill attention for the middle of a long prompt.
A prefill chunk that ends at least AISC_ATTN_WIN_MARGIN (4096) tokens before the end of its prompt attends to the
first AISC_ATTN_WIN_HEAD (1024) tokens of the prompt and to the W tokens before the chunk (plus the chunk itself,
causally) instead of the whole context. Every token's K/V is still computed and stored in every layer, and the last
tokens of the prompt (the question) and every decode step attend to the complete context. This removes the
quadratic part of a long prefill; it is an approximation (the K/V of mid-book tokens in deeper layers come from
hidden states that lack long-range attention), to be used only inside the accuracy criteria.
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
    def gather_stride(k_src, v_src, idx_ptr, lut_ptr, k_dst, v_dst, sp, sh, st, base, stride, limit,
                      KVH: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr):
        # one program per (scratch page, kv head): scratch token i <- sequence token min(base + i * stride, limit)
        p = tl.program_id(0)
        h = tl.program_id(1)
        t = tl.arange(0, PAGE)
        g = tl.minimum(base + (p * PAGE + t) * stride, limit)
        page_id = tl.load(idx_ptr + g // PAGE).to(tl.int64)
        d = tl.arange(0, D)[None, :]
        src = (page_id * sp + h * sh + (g % PAGE) * st)[:, None] + d
        dst = (((p * PAGE + t) * KVH + h) * D)[:, None] + d
        tl.store(k_dst + dst, tl.load(lut_ptr + tl.load(k_src + src).to(tl.int32)))
        tl.store(v_dst + dst, tl.load(lut_ptr + tl.load(v_src + src).to(tl.int32)))

    @triton.jit
    def gather_idx(k_src, v_src, idx_ptr, lut_ptr, k_dst, v_dst, tab_ptr, sp, sh, st,
                   KVH: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr):
        # one program per (scratch page, kv head): scratch token i of head h <- sequence token tab[i, h]
        p = tl.program_id(0)
        h = tl.program_id(1)
        t = tl.arange(0, PAGE)
        g = tl.load(tab_ptr + (p * PAGE + t) * KVH + h).to(tl.int64)
        page_id = tl.load(idx_ptr + g // PAGE).to(tl.int64)
        d = tl.arange(0, D)[None, :]
        src = (page_id * sp + h * sh + (g % PAGE) * st)[:, None] + d
        dst = (((p * PAGE + t) * KVH + h) * D)[:, None] + d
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

    return gather_dequant, merge, gather_stride, gather_idx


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
    WIN = int(os.environ.get("AISC_ATTN_WIN", "0"))
    WIN_HEAD = int(os.environ.get("AISC_ATTN_WIN_HEAD", "1024")) // 64 * 64
    WIN_MARGIN = int(os.environ.get("AISC_ATTN_WIN_MARGIN", "4096"))
    SP = int(os.environ.get("AISC_ATTN_SP", "0"))                         # far-context token stride (0 = off)
    SP_RECENT = int(os.environ.get("AISC_ATTN_SP_RECENT", "4352"))
    SP_MIN_CTX = int(os.environ.get("AISC_ATTN_SP_MIN_CTX", "32768"))
    MASS = os.environ.get("AISC_ATTN_MASS") == "1"     # diagnostic: attention mass kept by block-selection policies
    ERR = os.environ.get("AISC_ATTN_ERR") == "1"       # diagnostic: output error of sparse schemes against the exact result
    err = {"layer": 0, "calls": 0, "acc": {}}
    MASS_K = (1, 2, 4, 8)
    mass = {"layer": 0, "calls": 0, "acc": {}}
    st = {"broken": False, "res": None, "uses": 0, "verified": 0, "win": [0, 0, 0, 0]}   # chunks windowed / exact, tokens attended / of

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
            self.gather, self.merge, self.gather_s, self.gather_i = _kernels()
            self.o_tmp = torch.empty(MAX_Q, H, D, device=dev, dtype=dtype)
            self.acc = torch.empty(MAX_Q, H, D, device=dev, dtype=torch.float32)   # merged in fp32, rounded once
            ws = int(os.environ.get("AISC_ATTN_WS_MB", "16")) << 20
            # the paged BF16 kernel on trivially-indexed scratch pages is ~10 % faster than the ragged one
            self.w_full = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.w_last = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.w_head = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.w_rem = BatchPrefillWithPagedKVCacheWrapper(torch.empty(ws, dtype=torch.uint8, device=dev), "NHD")
            self.pages = torch.arange(cap // 64 + 1, dtype=torch.int32, device=dev)
            self.full_key = None
            self.head_key = None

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
        for i, (p0, p1, n, last, lw, tok) in enumerate(info["segs"]):
            t = tick(-1, 0)
            if tok is None:
                R.gather[(p1 - p0, KVH)](k8, v8, idx[p0:p1], R.lut, R.kbuf, R.vbuf, sp, sh, st_, KVH=KVH, PAGE=page, D=D)   # FP8 -> BF16, once
            else:                                                  # n sampled tokens: tok[0] + i * tok[1]
                R.gather_s[((n + page - 1) // page, KVH)](k8, v8, idx, R.lut, R.kbuf, R.vbuf, sp, sh, st_, tok[0], tok[1],
                                                         tok[0] + (n - 1) * tok[1], KVH=KVH, PAGE=page, D=D)
            t = tick(0, t)
            w = R.w_rem if last == 3 else (R.w_head if last == 2 else (R.w_last if last else R.w_full))
            if nseg == 1:
                return w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q])
            o2, s2 = w.run(q, (R.kpages, R.vpages), out=R.o_tmp[:Q], return_lse=True)     # lse is log2
            if lw:
                s2 = s2 + lw                                       # each sampled token stands for `stride` tokens
            if tm is not None:
                t_prev = t
            t = tick(1, t)
            if tm is not None and st["verified"] % 45 == 0:
                _log("   seg %d: n=%d causal=%s kernel %.1f ms", i, n, last, (t - t_prev) * 1e3)
            R.merge[(Q, H)](R.acc, R.s_acc, o2, s2, H=H, D=D, FIRST=(i == 0))             # exact merge in fp32
            if MASS:
                if i == 0:
                    ms = []
                ms.append(s2.float().clone())
            t = tick(2, t)
        if MASS:
            try:
                _mass_stats(ms, KVH)
            except Exception as e:  # noqa: BLE001
                _log("attn_mass: error %r", e)
        if ERR:
            try:
                _err_stats(q, k8, v8, info, sp, sh, st_)
            except Exception as e:  # noqa: BLE001
                _log("attn_err: error %r", e)
        return R.acc[:Q]

    def _approx(q, k8, v8, info, sp, sh, st_, pieces):
        """Attention of q over the given pieces [(page slots, causal, tokens, log2 weight)], merged in fp32."""
        R = st["res"]
        Q, H = q.shape[0], q.shape[1]
        KVH, D = R.kbuf.shape[1], R.kbuf.shape[2]
        page, idx = info["page"], info["idx"]
        if not hasattr(R, "acc2"):
            R.acc2 = torch.empty_like(R.acc)
            R.s_acc2 = torch.empty_like(R.s_acc)
            R.o_tmp2 = torch.empty_like(R.o_tmp)
            R.w_diag = BatchPrefillWithPagedKVCacheWrapper(torch.empty(16 << 20, dtype=torch.uint8, device=q.device), "NHD")
        qo = torch.tensor([0, Q], dtype=torch.int32)
        first = True
        for pg, causal, ntok, lw in pieces:
            if not isinstance(pg, tuple) and pg.dim() == 2:        # [ntok, KVH] sequence tokens per head
                np_ = (ntok + page - 1) // page
                tab = pg
                if ntok % page:
                    tab = torch.cat([pg, pg[-1:].expand(np_ * page - ntok, -1)])
                R.gather_i[(np_, KVH)](k8, v8, idx, R.lut, R.kbuf, R.vbuf, tab.int().contiguous(), sp, sh, st_,
                                       KVH=KVH, PAGE=page, D=D)
            elif isinstance(pg, tuple):                            # (first token, stride): ntok sampled tokens
                np_ = (ntok + page - 1) // page
                R.gather_s[(np_, KVH)](k8, v8, idx, R.lut, R.kbuf, R.vbuf, sp, sh, st_, pg[0], pg[1],
                                       pg[0] + (ntok - 1) * pg[1], KVH=KVH, PAGE=page, D=D)
            else:
                np_ = int(pg.numel())
                if np_ == 0:
                    continue
                R.gather[(np_, KVH)](k8, v8, idx[pg].contiguous(), R.lut, R.kbuf, R.vbuf, sp, sh, st_, KVH=KVH, PAGE=page, D=D)
            R.w_diag.plan(qo, torch.tensor([0, np_], dtype=torch.int32), R.pages[:np_],
                          torch.tensor([ntok - (np_ - 1) * page], dtype=torch.int32), causal=causal, **info["common"])
            o2, s2 = R.w_diag.run(q, (R.kpages, R.vpages), out=R.o_tmp2[:Q], return_lse=True)
            if lw:
                s2 = s2 + lw
            R.merge[(Q, H)](R.acc2, R.s_acc2, o2, s2, H=H, D=D, FIRST=first)
            first = False
        return R.acc2[:Q]

    def _err_stats(q, k8, v8, info, sp, sh, st_):
        import math
        lay = err["layer"]
        err["layer"] += 1
        R = st["res"]
        Q = q.shape[0]
        page, L = info["page"], info["L"]
        npages = info["idx"].numel()
        if L < 40000:
            return
        dev = q.device
        ox = R.acc[:Q].clone()
        den = ox.pow(2).sum((0, 2)).clamp_min(1e-20)
        capp = R.cap // page
        hp = 16                                                    # head: 1024 tokens
        ar = lambda a, b, step=1: torch.arange(a, b, step, device=dev)   # noqa: E731

        def last(recent):                                          # (first page, piece) of the causal tail
            p0 = max(npages - ((recent + Q + page - 1) // page + 1), hp)
            return p0, (ar(p0, npages), True, L - p0 * page, 0.0)

        def strided(p0, p1, r, weight=True, phase=None):
            ph = (err["calls"] + lay) % r if phase is None else phase
            pg = ar(p0 + ph, p1, r)
            out = []
            for i in range(0, int(pg.numel()), capp):
                c = pg[i:i + capp]
                out.append((c, False, int(c.numel()) * page, math.log2(r) if weight else 0.0))
            return out

        def tstrided(p0, p1, r):                                   # every r-th token of pages [p0, p1)
            ph = (err["calls"] + lay) % r
            first, end = p0 * page + ph, p1 * page
            n = (end - first + r - 1) // r
            out = []
            ctok = (R.cap // page - 1) * page
            for i in range(0, n, ctok):
                c = min(ctok, n - i)
                out.append(((first + i * r, r), False, c, math.log2(r)))
            return out

        head = (ar(0, hp), False, hp * page, 0.0)
        schemes = {}

        def scores(t0, t1, nq):
            """Attention mass on every token of [t0, t1) from nq sampled query rows (and from every 4th of them),
            summed over the query heads of each KV head -> two [n, KVH] tensors."""
            H = q.shape[1]
            KVH, D = R.kbuf.shape[1], R.kbuf.shape[2]
            G = H // KVH
            rows = torch.linspace(0, Q - 1, nq, device=dev).long()
            qs = q[rows].float().view(nq, KVH, G, D)
            lse = (R.s_acc[:Q][rows].float() * math.log(2.0)).view(nq, KVH, G)
            scale = info["common"]["sm_scale"]
            o1, o2 = [], []
            for a0 in range(t0, t1, 8192):
                n = min(8192, t1 - a0)
                R.gather_s[((n + page - 1) // page, KVH)](k8, v8, info["idx"], R.lut, R.kbuf, R.vbuf, sp, sh, st_, a0, 1,
                                                         a0 + n - 1, KVH=KVH, PAGE=page, D=D)
                pm = (torch.einsum("qhgd,nhd->qhgn", qs, R.kbuf[:n].float()) * scale - lse[..., None]).exp()
                o1.append(pm.sum((0, 2)).t())
                o2.append(pm[::4].sum((0, 2)).t())
            return torch.cat(o1), torch.cat(o2)

        def selected(score, t0, frac, r):
            """Pieces: the top `frac` of the tokens per KV head (exact) + every r-th of the others (weighted)."""
            n, KVH = score.shape
            m = max(int(n * frac), 1)
            top = score.topk(m, dim=0).indices
            mask = torch.zeros(n, KVH, dtype=torch.bool, device=dev)
            mask.scatter_(0, top, True)
            out = []
            tabs = [(top.sort(0).values + t0, 0.0)]
            if r:
                rest = (~mask) & (((~mask).cumsum(0) - 1) % r == (err["calls"] + lay) % r)
                cnt = int(rest.sum(0).min())
                pos = torch.arange(n, device=dev)[:, None].expand(n, KVH)
                tabs.append((torch.where(rest, pos, n + pos).sort(0).values[:cnt] + t0, math.log2(r)))
            ctok = (R.cap // page - 1) * page
            for tab, lw in tabs:
                for i in range(0, tab.shape[0], ctok):
                    c = tab[i:i + ctok]
                    out.append((c, False, c.shape[0], lw))
            return out
        p16, l16 = last(16384)
        schemes["win16k"] = [head, l16]
        p4, l4 = last(4352)
        schemes["win4k"] = [head, l4]
        for r in (4, 8, 16):
            if (p4 - hp) // r + 1 <= 2 * capp:
                schemes["s%d" % r] = [head] + strided(hp, p4, r) + [l4]
        schemes["s8raw"] = [head] + strided(hp, p4, 8, weight=False) + [l4]
        for r in (4, 8, 16, 32):
            schemes["t%d" % r] = [head] + tstrided(hp, p4, r) + [l4]
        schemes["t1"] = [head] + tstrided(hp, p4, 1) + [l4]        # self-check: must reproduce the exact result
        if os.environ.get("AISC_ATTN_ERR_SEL", "1") == "1":
            for k_ in ("s4", "s8", "s16", "s8raw", "s8+8k", "s16+16k", "win4k", "t32", "t1"):
                schemes.pop(k_, None)
            s128, s32 = scores(hp * page, p4 * page, 128)
            schemes["q32:8+t16"] = [head] + selected(s32, hp * page, 1 / 8, 16) + [l4]
            schemes["q32:16+t16"] = [head] + selected(s32, hp * page, 1 / 16, 16) + [l4]
            schemes["q32:8+t32"] = [head] + selected(s32, hp * page, 1 / 8, 32) + [l4]
            schemes["q32:8"] = [head] + selected(s32, hp * page, 1 / 8, 0) + [l4]
            schemes["q32:4+t16"] = [head] + selected(s32, hp * page, 1 / 4, 16) + [l4]
            schemes["q128:8+t16"] = [head] + selected(s128, hp * page, 1 / 8, 16) + [l4]
            schemes["q128:16+t16"] = [head] + selected(s128, hp * page, 1 / 16, 16) + [l4]
        p8, l8 = last(8704)
        schemes["s8+8k"] = [head] + strided(hp, p8, 8) + [l8]
        schemes["s16+16k"] = [head] + strided(hp, p16, 16) + [l16]
        bucket = 0 if L < 90000 else (1 if L < 160000 else 2)
        for name, pieces in schemes.items():
            oa = _approx(q, k8, v8, info, sp, sh, st_, pieces)
            e = ((oa - ox).pow(2).sum((0, 2)) / den).sqrt()        # per head
            tok = sum(p[2] if isinstance(p[0], tuple) or p[0].dim() == 2 else int(p[0].numel()) * page for p in pieces)
            a = err["acc"].setdefault((lay, bucket, name), [0, 0.0, 0.0, 0.0])
            a[0] += 1
            a[1] += e.mean().item()
            a[2] = max(a[2], e.max().item())
            a[3] += tok / L
        err["calls"] += 1
        if err["calls"] % 100 == 0:
            acc = err["acc"]
            for la in sorted({k[0] for k in acc}):
                for bu in sorted({k[1] for k in acc if k[0] == la}):
                    parts = ["%s %.1f/%.0f/%.0f%%" % (k[2], 100 * a[1] / a[0], 100 * a[2], 100 * a[3] / a[0])
                             for k, a in acc.items() if k[0] == la and k[1] == bu]
                    cnt = max(a[0] for k, a in acc.items() if k[0] == la and k[1] == bu)
                    _log("attn_err L%d ctx%d n=%d | %s", la, bu, cnt, " | ".join(parts))

    def _mass_stats(ms, KVH):
        """Share of each query/head's attention mass that falls outside the kept segments, for several policies.
        Segment 0 (prompt head) and the last segment (the chunk itself + the most recent past) are always kept;
        a policy keeps k of the n-2 segments between them."""
        lay = mass["layer"]
        mass["layer"] += 1
        n = len(ms)
        if n < 7:
            return
        S = torch.stack(ms)                                        # [n, Q, H], log2
        w = torch.exp2(S - S.max(0, keepdim=True).values)
        m = w / w.sum(0, keepdim=True)
        Q, H = m.shape[1], m.shape[2]
        G = H // KVH
        base = m[0] + m[n - 1]
        mid = m[1:n - 1]                                           # [n-2, Q, H]
        nm = n - 2
        tot = mid.sum((1, 2))                                      # chunk-level mass per segment
        per_kvh = mid.view(nm, Q, KVH, G).sum((1, 3))              # [nm, KVH]
        samp = mid[:, ::34].reshape(nm, -1, KVH, G).sum((1, 3))    # the same from 64 sampled query rows
        bucket = 0 if n < 16 else (1 if n < 40 else 2)

        def put(name, k, cap):
            loss = (1.0 - cap).clamp_min(0.0)
            a = mass["acc"].setdefault((lay, bucket, name, k), [0, 0.0, 0.0, 0.0, 0.0])
            a[0] += 1
            a[1] += loss.mean().item()
            a[2] += (loss > 0.1).float().mean().item()
            a[3] += (loss > 0.3).float().mean().item()
            a[4] = max(a[4], loss.mean(0).max().item())             # worst head (mean over the chunk's queries)

        def headsel(score, k):                                     # per-KV-head top-k segments -> captured mass
            idx = score.topk(k, dim=0).indices                     # [k, KVH]
            mk = torch.zeros(nm, KVH, device=mid.device)
            mk.scatter_(0, idx, 1.0)
            return (mid * mk.repeat_interleave(G, dim=1)[:, None, :]).sum(0)

        put("none", 0, base)
        for k in MASS_K:
            if k > nm:
                continue
            put("win", k, base + mid[nm - k:].sum(0))
            put("top", k, base + mid[tot.topk(k).indices].sum(0))
            put("toph", k, base + headsel(per_kvh, k))
            put("tops", k, base + headsel(samp, k))
            if k >= 2:
                r = k // 2                                         # r most recent + (k - r) selected among the rest
                if nm - r >= k - r:
                    sc = samp.clone()
                    sc[nm - r:] = -1.0
                    put("mix", k, base + mid[nm - r:].sum(0) + headsel(sc, k - r))
        mass["calls"] += 1
        if mass["calls"] % 200 == 0:
            _mass_report()

    def _mass_report():
        acc = mass["acc"]
        for lay in sorted({k[0] for k in acc}):
            for bucket in sorted({k[1] for k in acc if k[0] == lay}):
                parts = []
                for name in ("none", "win", "top", "toph", "tops", "mix"):
                    for k in (0,) + MASS_K:
                        a = acc.get((lay, bucket, name, k))
                        if a:
                            parts.append("%s%d %.2f/%.1f/%.1f/%.1f" % (name, k, 100 * a[1] / a[0], 100 * a[2] / a[0],
                                                                      100 * a[3] / a[0], 100 * a[4]))
                cnt = acc[(lay, bucket, "none", 0)][0]
                _log("attn_mass L%d ctx%d n=%d | %s", lay, bucket, cnt, " | ".join(parts))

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
                if SP > 1:
                    _log("attn_sp: sampled far-context prefill attention ON: every %d-th token (weighted) beyond the first %d and "
                         "the last %d tokens; dense for the last %d prompt tokens and all decode steps", SP, WIN_HEAD, SP_RECENT, WIN_MARGIN)
                if WIN > 0:
                    _log("attn_win: windowed prefill attention ON: window %d tokens + head %d, dense for the last %d "
                         "prompt tokens and all decode steps", WIN, WIN_HEAD, WIN_MARGIN)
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
            hp = 0
            if WIN > 0:
                # windowed: only for a chunk known to end >= WIN_MARGIN tokens before the end of its prompt
                from .dce import REMAINING
                left = REMAINING.get(L)
                wstart = npages - ((WIN + Q + page - 1) // page + 1)     # first page of the window
                if left is not None and left >= WIN_MARGIN and wstart > WIN_HEAD // page:
                    hp = WIN_HEAD // page
                    p0 = wstart
                    if hp:
                        segs.append((0, hp, hp * page, 2, 0.0, None))
                    st["win"][0] += 1
                    st["win"][2] += L - (p0 - hp) * page
                else:
                    st["win"][1] += 1
                    st["win"][2] += L
                st["win"][3] += L
            rem = None
            if SP > 1 and not segs:
                # sampled far context: head exact, every SP-th token of the middle (weighted), recent part + chunk exact
                from .dce import REMAINING
                import math
                left = REMAINING.get(L)
                hp_ = WIN_HEAD // page
                pr = npages - ((SP_RECENT + Q + page - 1) // page + 1)
                if left is not None and left >= WIN_MARGIN and L >= SP_MIN_CTX and pr > hp_ + 4 * SP:
                    hp = hp_
                    segs.append((0, hp, hp * page, 2, 0.0, None))
                    first = hp * page + st["uses"] % SP
                    nsamp = (pr * page - first + SP - 1) // SP
                    lw = math.log2(SP)
                    i0 = 0
                    while nsamp - i0 >= sp * page:
                        segs.append((0, sp, sp * page, False, lw, (first + i0 * SP, SP)))
                        i0 += sp * page
                    if nsamp - i0 > 0:
                        rem = nsamp - i0
                        segs.append((0, 0, rem, 3, lw, (first + i0 * SP, SP)))
                    p0 = pr
                    st["win"][0] += 1
                    st["win"][2] += hp * page + nsamp + (L - pr * page)
                else:
                    st["win"][1] += 1
                    st["win"][2] += L
                st["win"][3] += L
            while npages - p0 > sp + tail:
                segs.append((p0, p0 + sp, sp * page, False, 0.0, None))
                p0 += sp
            n_last = L - p0 * page
            if (npages - p0) * page > R.cap or n_last < Q:
                return md
            segs.append((p0, npages, n_last, True, 0.0, None))
            H, KVH, D = self.num_qo_heads, self.num_kv_heads, self.head_dim
            qo = torch.tensor([0, Q], dtype=torch.int32)
            common = dict(num_qo_heads=H, num_kv_heads=KVH, head_dim_qk=D, page_size=page, sm_scale=self.sm_scale,
                          q_data_type=self.q_data_type_prefill, kv_data_type=self.q_data_type_prefill)
            if any(s_[3] is False for s_ in segs[:-1]) and R.full_key != Q:
                R.w_full.plan(qo, torch.tensor([0, sp], dtype=torch.int32), R.pages[:sp],
                              torch.tensor([page], dtype=torch.int32), causal=False, **common)
                R.full_key = Q
            if rem:
                npr = (rem + page - 1) // page
                R.w_rem.plan(qo, torch.tensor([0, npr], dtype=torch.int32), R.pages[:npr],
                             torch.tensor([rem - (npr - 1) * page], dtype=torch.int32), causal=False, **common)
            if hp and R.head_key != (Q, hp):
                R.w_head.plan(qo, torch.tensor([0, hp], dtype=torch.int32), R.pages[:hp],
                              torch.tensor([page], dtype=torch.int32), causal=False, **common)
                R.head_key = (Q, hp)
            np_last = npages - p0
            R.w_last.plan(qo, torch.tensor([0, np_last], dtype=torch.int32), R.pages[:np_last],
                          torch.tensor([n_last - (np_last - 1) * page], dtype=torch.int32), causal=True, **common)
            proxy = object.__new__(Proxy)
            proxy.__dict__.update(real.__dict__)
            proxy._aisc_real = real
            proxy._aisc_info = dict(idx=common_attn_metadata.block_table_tensor[r, :npages].contiguous(), page=page, L=L, segs=segs,
                                    hnd=fi.get_flashinfer_layout_string(md.kv_cache_layout) == "HND")
            proxy._aisc_info["common"] = common
            md.prefill = fi.FIPrefill(wrapper=proxy)
            mass["layer"] = 0
            err["layer"] = 0
            st["uses"] += 1
            if st["uses"] in (1, 100, 1000, 10000):
                _log("attn_bf16: active (step #%d, L=%d, Q=%d, %d segments)", st["uses"], L, Q, len(segs))
            if (WIN > 0 or SP > 1) and st["uses"] % 2000 == 0:
                w_ = st["win"]
                _log("attn_win: %d chunk-layers windowed, %d exact; attended %.1f %% of the context tokens",
                     w_[0], w_[1], 100.0 * w_[2] / max(w_[3], 1))
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("attn_bf16: disabled after build error %r; using the stock kernel", e)
        return md

    fi.FlashInferMetadataBuilder.build = build
