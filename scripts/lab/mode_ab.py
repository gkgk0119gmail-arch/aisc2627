"""Interleaved prefill-speed A/B of run-time modes on one lab server: per round and mode -> write the mode file, reset the
prefix cache, send one cold request with max_tokens=N, record TTFT and the mean SM clock (sampled every 50 ms).
Prefill is compute-bound, so GPU cycles = TTFT x mean clock are comparable although the card's clock drifts.
usage (from samsung_2627/): mode_ab.py <req id> <rounds> <max_tokens> mode1 mode2 ...  ('+'-joined words, 'base' = empty)"""
import asyncio, sys, time, json, urllib.request, subprocess, statistics as S
sys.path.insert(0, "2627/client")
import aiohttp, bench
from transformers import AutoTokenizer
BASE = "http://localhost:8011"; MF = "results/labmode/mode"
tok = AutoTokenizer.from_pretrained("models/Qwen3.5-9B")
reqs = {r["id"]: r for r in bench.build_requests(tok, bench.SEED)}
rid, rounds, mt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); modes = sys.argv[4:]
res = {m: [] for m in modes}
async def one(s, m):
    open(MF, "w").write("" if m == "base" else " ".join(m.split("+"))); time.sleep(1.2)
    urllib.request.urlopen(urllib.request.Request(BASE + "/reset_prefix_cache", method="POST")).read(); time.sleep(0.5)
    r = reqs[rid]; payload = {"model": "submission", "prompt": r["prompt"], "max_tokens": mt, "temperature": 0.0, "stream": True}
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-lms", "50"], stdout=subprocess.PIPE, text=True)
    t0 = time.perf_counter(); first = None; text = ""
    async with s.post(BASE + "/v1/completions", json=payload) as resp:
        async for line in resp.content:
            d = line.decode().strip()
            if not d.startswith("data:") or d.endswith("[DONE]"): continue
            j = json.loads(d[5:])
            if j["choices"] and j["choices"][0].get("text"):
                first = first or time.perf_counter() - t0; text += j["choices"][0]["text"]
    mon.terminate(); clk = [int(x) for x in mon.communicate()[0].split() if x.strip().isdigit()]
    mclk = sum(clk) / max(1, len(clk)); gcyc = first * mclk / 1e3
    res[m].append(gcyc)
    print(f"{m:26s} ttft {first:7.2f} s  mean SM clock {mclk:6.0f} MHz ({min(clk)}-{max(clk)})  => {gcyc:6.1f} Gcycles  out {text[:24]!r}", flush=True)
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for i in range(rounds):
            for m in (modes if i % 2 == 0 else modes[::-1]): await one(s, m)
    b = S.mean(res[modes[0]])
    for m in modes:
        v = res[m]; print(f"== {m:26s} Gcycles mean {S.mean(v):7.1f} sd {S.pstdev(v):5.1f}  vs {modes[0]}: {S.mean(v) / b:.3f}  ({' '.join('%.1f' % x for x in v)})")
asyncio.run(main())
