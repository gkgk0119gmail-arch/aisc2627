"""Check libcpuattn.so against a float64 numpy reference (both layouts, partial last page) and time it.
usage: python test_cpuattn.py [threads]"""
import ctypes, sys, time, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "../../aisc_patches/aisc_patches/libcpuattn.so"))
class Req(ctypes.Structure):
    _fields_ = [("blocks", ctypes.POINTER(ctypes.c_void_p)), ("nblocks", ctypes.c_int), ("ntok", ctypes.c_int),
                ("q", ctypes.c_void_p), ("out", ctypes.c_void_p), ("lse", ctypes.c_void_p)]
lib.ca_init.argtypes = [ctypes.c_int] * 4 + [ctypes.c_long] * 3 + [ctypes.c_int]
lib.ca_run.argtypes = [ctypes.POINTER(Req), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
H, G, PT, PPB, D = 4, 4, 64, 17, 256
x = np.arange(256); m, e, s = x & 7, (x >> 3) & 15, x >> 7
LUT = np.where(e > 0, (1 + m / 8) * 2.0 ** (e - 7), m / 512) * np.where(s, -1, 1)
hnd = (sys.argv[2] if len(sys.argv) > 2 else "hnd") == "hnd"
nth = int(sys.argv[1]) if len(sys.argv) > 1 else 20
if hnd: sp, sh, st = H * PT * 2 * D, PT * 2 * D, 2 * D          # [page][head][tok][K|V]
else:   sp, sh, st = PT * H * 2 * D, 2 * D, H * 2 * D          # [page][tok][head][K|V]
assert lib.ca_init(H, G, PT, PPB, sp, sh, st, nth) == 0
rng = np.random.default_rng(0)
def mkblocks(n):
    b = rng.integers(0, 256, size=(n, PPB * H * PT * 2 * D), dtype=np.uint8)
    b[(b & 0x7f) == 0x7f] = 0
    b[(b & 0x78) > 0x50] &= 0xa7       # keep magnitudes moderate
    return np.ascontiguousarray(b)
def run(reqs, nt, bpj=8):
    arr = (Req * len(reqs))(); keep = []
    for i, (blocks, ntok, q) in enumerate(reqs):
        ptrs = (ctypes.c_void_p * len(blocks))(*[blocks[j].ctypes.data for j in range(len(blocks))])
        out = np.empty((nt, H * G, D), np.float32); lse = np.empty((nt, H * G), np.float32)
        keep.append((ptrs, out, lse))
        arr[i] = Req(ptrs, len(blocks), ntok, q.ctypes.data, out.ctypes.data, lse.ctypes.data)
    t = time.perf_counter(); rc = lib.ca_run(arr, len(reqs), nt, 1 / 16, bpj); dt = time.perf_counter() - t
    assert rc == 0, rc
    return [(k[1], k[2]) for k in keep], dt
def ref(blocks, ntok, q, nt):
    v = blocks.reshape((len(blocks), PPB, H, PT, 2 * D) if hnd else (len(blocks), PPB, PT, H, 2 * D))
    if not hnd: v = v.transpose(0, 1, 3, 2, 4)
    v = v.transpose(2, 0, 1, 3, 4).reshape(H, -1, 2 * D)[:, :ntok]          # [H][tok][2D]
    K, V = LUT[v[..., :D]], LUT[v[..., D:]]
    out = np.empty((nt, H * G, D)); lse = np.empty((nt, H * G))
    for t in range(nt):
        for g in range(H * G):
            sc = K[g // G] @ q[t, g].astype(np.float64) / 16
            mx = sc.max(); p = np.exp(sc - mx)
            out[t, g] = p @ V[g // G] / p.sum(); lse[t, g] = (mx + np.log(p.sum())) / np.log(2)
    return out, lse
for nt in (1, 2, 3):
    reqs = []
    for nb, ntok in ((3, 3 * 1088), (5, 4 * 1088 + 700), (1, 37)):
        reqs.append((mkblocks(nb), ntok, np.ascontiguousarray(rng.standard_normal((nt, H * G, D)).astype(np.float32) * 0.5)))
    res, _ = run(reqs, nt)
    for (blocks, ntok, q), (out, lse) in zip(reqs, res):
        ro, rl = ref(blocks, ntok, q, nt)
        print(f"nt={nt} ntok={ntok}: out max abs diff {np.abs(out - ro).max():.2e} (max |ref| {np.abs(ro).max():.2f}), lse diff {np.abs(lse - rl).max():.2e}")
# timing: 3 requests x 125 blocks, 9 'layers' each on different memory
nb, nt, layers = 125, 2, 9
big = [[mkblocks(nb) for _ in range(layers)] for _ in range(3)]
q = np.ascontiguousarray(rng.standard_normal((nt, H * G, D)).astype(np.float32) * 0.5)
for rep in range(3):
    tot = 0
    for l in range(layers):
        _, dt = run([(big[r][l], nb * 1088, q) for r in range(3)], nt)
        tot += dt
    print(f"3 requests x {nb} blocks x {layers} layers, nt={nt}, {nth} threads: {tot * 1e3:.0f} ms per step = {tot * 1e3 / 3:.1f} ms per decoder-step, {tot / 3 * nth:.2f} core-s")
_, dt = run([(big[0][0], nb * 1088, q)], nt)
print(f"one request, one layer: {dt * 1e3:.2f} ms")
