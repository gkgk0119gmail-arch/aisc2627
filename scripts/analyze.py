"""Summarize a bench run: errors, req/s, accuracy per kind, TTFT/TPOT percentiles. usage: analyze.py <results_dir> [ref_results_dir]
Failed requests have accuracy=None; reference comparison uses only requests that succeeded in both runs."""
import json, sys, statistics as st
def load(d):
    return {r["id"]: r for r in json.load(open(f"{d}/tasks.json"))["stages"][0]["requests"]}
ok = lambda r: r.get("accuracy") is not None
d = sys.argv[1]; R = load(d); S = json.load(open(f"{d}/summary.json"))["overall"]
pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
tt = [r["ttft_ms"] / 1000 for r in R.values() if r["ttft_ms"]]; tp = [r["tpot_ms"] for r in R.values() if r["tpot_ms"]]
print(f"{d}: err={S['num_errors']} dur={S['duration_s']}s req/s={S['req_throughput']} acc={S['accuracy']}")
print(f"  TTFT s p50={pct(tt,.5):.1f} p90={pct(tt,.9):.1f} max={max(tt):.1f} | TPOT ms p50={pct(tp,.5):.1f} p90={pct(tp,.9):.1f} max={max(tp):.1f}")
for k in ("en_sum", "en_sum_next", "en_sum_blank"):
    a = [r["accuracy"] for r in R.values() if r["kind"] == k and ok(r)]
    if a: print(f"  {k:<13} n={len(a)} acc={st.mean(a):.3f} min={min(a):.3f}")
if len(sys.argv) > 2:
    B = load(sys.argv[2]); bad = []
    common = [i for i in R if ok(R[i]) and i in B and ok(B[i])]
    ratio = st.mean(R[i]["accuracy"] for i in common) / st.mean(B[i]["accuracy"] for i in common)
    for i in common:
        r, b = R[i]["accuracy"], B[i]["accuracy"]
        if b > 0 and r < 0.6 * b: bad.append((i, r, b))
    print(f"  vs ref {sys.argv[2]} on {len(common)} common ok requests: mean ratio={ratio:.3f} (need ≥0.95), per-request <60% of ref: {len(bad)}")
    for x in bad: print(f"    {x[0]}: {x[1]:.3f} vs ref {x[2]:.3f}")
    print("  per-request diffs (|Δ|>0.1):")
    for i in common:
        r, b = R[i]["accuracy"], B[i]["accuracy"]
        if abs(r - b) > 0.1: print(f"    {i}: {r:.3f} vs ref {b:.3f}")
