"""One-line-per-run summary for the scenario matrix. usage: summ.py <results_dir>[:k]...  (k = TIME_SCALE; read from run.log [scenario] line if omitted)"""
import json, re, sys, statistics as st
# cold single-run TTFT vs prompt length, fitted on single_v1 (3090): 39 s @73.7k, 73 s @105k, 110 s @144k
def est_solo(n):
    k = n / 1000.0
    return 0.283 * k + 0.00334 * k * k

SOLO = {"en_sum": (40.0, 56.0), "en_sum_next": (54.0, 72.5), "en_sum_blank": (73.0, 170.0)}  # local single-run (TTFT s, TPOT ms), single_v1
for arg in sys.argv[1:]:
    d, _, kk = arg.partition(":")
    S = json.load(open(f"{d}/summary.json"))["overall"]
    R = json.load(open(f"{d}/tasks.json"))["stages"][0]["requests"]
    log = open(f"{d}/run.log").read()
    m = re.search(r"\[scenario\] k=([\d.]+)", log); k = float(kk) if kk else (float(m.group(1)) if m else 1.0)
    ok = [r for r in R if r["error"] is None and r["ttft_ms"] is not None]
    norm = len(ok) / (S["duration_s"] / k)
    worst_tt = max(r["ttft_ms"] / 1000 / SOLO[r["kind"]][0] for r in ok if r["ttft_ms"])
    worst_sz = max(r["ttft_ms"] / 1000 / est_solo(r["input_tokens"]) for r in ok if r["ttft_ms"])  # vs a cold solo run of *that* prompt
    worst_tp = max(r["tpot_ms"] / SOLO[r["kind"]][1] for r in ok if r["tpot_ms"] and r["output_tokens"] > 8)
    print(f"{d.rstrip('/').split('/')[-1]:<22} k={k:<4} err={S['num_errors']} dur={S['duration_s']:>7.0f} norm_req/s={norm:.4f} acc={S['accuracy']:.4f} "
          f"TTFT mean/max={st.mean(r['ttft_ms']/1000 for r in ok):.0f}/{max(r['ttft_ms']/1000 for r in ok):.0f}s  TPOT mean/max={st.mean(r['tpot_ms'] for r in ok if r['tpot_ms']):.0f}/{max(r['tpot_ms'] for r in ok if r['tpot_ms']):.0f}ms  "
          f"worst TTFT/solo={worst_tt:.1f}x (size-aware {worst_sz:.1f}x) worst TPOT/solo(out>8)={worst_tp:.1f}x")
