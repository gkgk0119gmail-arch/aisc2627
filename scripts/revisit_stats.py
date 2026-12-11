"""How are requests served whose book was already prefilled? usage: revisit_stats.py <results_dir> [...]
Arrival offsets are not stored by the client; they are re-drawn here exactly as client/bench.py draws them
(seeded exponential gaps at 0.1 req/s, assigned in send order) and scaled by the run's TIME_SCALE k, which is read
from the "[scenario] k=..." line of <results_dir>.out. Burst runs (BURST>0) are not supported.
Classes: first    = first request of its book (cold prefill)
         early    = arrives before that first request has produced its first token (has to wait for the prefill)
         revisit  = arrives after it (the book is in the GPU cache or in the host store: ideally about a second)"""
import json, random, re, statistics as st, sys

def est(n):
    k = n / 1000.0
    return 0.283 * k + 0.00334 * k * k

def stats(name, xs):
    if not xs:
        return f"  {name:<8} n=0"
    xs = sorted(xs); p = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]
    return f"  {name:<8} n={len(xs):<4} TTFT s: median {p(.5):7.1f}  p90 {p(.9):7.1f}  max {xs[-1]:7.1f}  mean {st.mean(xs):7.1f}"

for d in sys.argv[1:]:
    d = d.rstrip("/")
    head = open(d + ".out").read()
    m = re.search(r"\[scenario\] k=([\d.]+) .*? burst=(\d+) n=(\d+) last_arrival=([\d.]+)s", head)
    k, burst, n, last = float(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
    R = sorted(json.load(open(d + "/tasks.json"))["stages"][0]["requests"], key=lambda r: r["seq"])
    assert burst == 0 and len(R) == n
    rng = random.Random("20261201:sample:arrival"); t = 0.0; off = []
    for _ in range(n):
        t += rng.expovariate(0.1); off.append(t * k)
    assert abs(off[-1] - last) < 0.2, (off[-1], last)
    ready = {}  # book -> time its first request produced a first token
    cls = {"first": [], "early": [], "revisit": []}; late = []; ratios = []
    for r, a in zip(R, off):
        if r["ttft_ms"] is None:
            continue
        ttft = r["ttft_ms"] / 1000; b = r["ref"]
        ratios.append(ttft / est(r["input_tokens"]))
        if b not in ready:
            ready[b] = a + ttft; cls["first"].append(ttft)
        elif a < ready[b]:
            cls["early"].append(ttft)
        else:
            cls["revisit"].append(ttft)
            if ttft > 30:
                late.append((round(ttft), r["id"], r["input_tokens"]))
    S = json.load(open(d + "/summary.json"))["overall"]
    dur = S["duration_s"]
    print(f"{d.split('/')[-1]}: k={k} n={n} errors={S['num_errors']} duration {dur:.0f} s (last arrival {last:.0f} s, tail {dur - last:.0f} s) "
          f"norm req/s {n / (dur / k):.4f}  TTFT ratio max {max(ratios):.1f}, >10x {sum(x > 10 for x in ratios)}")
    for c in ("first", "early", "revisit"):
        print(stats(c, cls[c]))
    if late:
        late.sort(reverse=True)
        print(f"  revisits with TTFT > 30 s: {len(late)} of {len(cls['revisit'])}; worst: " + ", ".join(f"{i} {t}s" for t, i, _ in late[:6]))
