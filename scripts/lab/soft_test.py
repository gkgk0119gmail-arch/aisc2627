"""Head-of-line blocking micro-scenario on one lab server (needs len(A) + len(B) > KV pool): per mode -> reset the prefix
cache, send the summary of book A; at its first token send the summary of book B (cold), then two siblings of A (2 s, 4 s
later) and one sibling of B (6 s later). Prints when each request got its first token / finished (seconds from the start)
and the time until everything is done. Upstream holds B until every request on A has finished.
usage (from samsung_2627/): soft_test.py <bookA> <bookB> mode1 mode2 ...   ('+'-joined words, 'base' = empty)"""
import asyncio, sys, time, urllib.request
sys.path.insert(0, "2627/client")
import aiohttp, bench
from transformers import AutoTokenizer
BASE = "http://localhost:8011"; MF = "results/labmode/mode"
tok = AutoTokenizer.from_pretrained("models/Qwen3.5-9B")
reqs = {r["id"]: r for r in bench.build_requests(tok, bench.SEED)}
A, B = sys.argv[1], sys.argv[2]; modes = sys.argv[3:]
PLAN = [(f"en_sum/{B}/0", 0.0), (f"en_sum_next/{A}/0", 2.0), (f"en_sum_blank/{A}/0", 4.0), (f"en_sum_next/{B}/0", 6.0)]
async def one(s, m):
    open(MF, "w").write("" if m == "base" else " ".join(m.split("+"))); time.sleep(1.2)
    urllib.request.urlopen(urllib.request.Request(BASE + "/reset_prefix_cache", method="POST")).read(); time.sleep(0.5)
    t0 = time.perf_counter()
    ra = dict(reqs[f"en_sum/{A}/0"]); ta = asyncio.create_task(bench.send_request(s, BASE, "submission", ra))
    while ra["first_token"] is None and not ta.done(): await asyncio.sleep(0.05)
    t1 = time.perf_counter(); rs = [ra]; tasks = [ta]
    for rid, dt in PLAN:
        await asyncio.sleep(max(0.0, t1 + dt - time.perf_counter()))
        r = dict(reqs[rid]); rs.append(r); tasks.append(asyncio.create_task(bench.send_request(s, BASE, "submission", r)))
    await asyncio.gather(*tasks)
    print(f"== {m}: all done at {time.perf_counter() - t0:.1f} s")
    for r in rs:
        n = len(tok(r["output"] or "")["input_ids"]); dec = r["done"] - (r["first_token"] or r["done"])
        print(f"   {r['id']:20s} sent {r['sent'] - t0:6.1f}  first {(r['first_token'] or 0) - t0:6.1f}  done {r['done'] - t0:6.1f}  "
              f"ttft {(r['first_token'] or 0) - r['sent']:6.1f}  out {n:4d} tok  {1000 * dec / max(1, n - 1):6.1f} ms/tok  {r['error'] or ''}", flush=True)
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for m in modes: await one(s, m)
asyncio.run(main())
