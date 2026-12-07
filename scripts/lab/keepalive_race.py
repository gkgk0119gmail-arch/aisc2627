"""Reproduce the HTTP keep-alive race: the server (uvicorn) closes an idle keep-alive connection after
VLLM_HTTP_TIMEOUT_KEEP_ALIVE seconds (default 5); a client that reuses the pooled connection at that very moment gets
'ServerDisconnectedError' = one failed request. The official client (one aiohttp session, pooled connections) is exposed
whenever a request is sent ~5.00 s after another response finished.
16 workers: send a tiny request, wait `delay` seconds after it completes, send the next one on the same session.
usage: keepalive_race.py <base_url> <center_s> <half_width_ms> <n per worker>"""
import asyncio, sys, random, collections
import aiohttp
base, center, half, n = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]) / 1000, int(sys.argv[4])
async def one(s):
    payload = {"model": "submission", "prompt": "Hello", "max_tokens": 1, "temperature": 0.0, "stream": True}
    async with s.post(base + "/v1/completions", json=payload) as r:
        async for _ in r.content: pass
async def worker(res):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120), connector=aiohttp.TCPConnector(limit=0)) as s:
        await one(s)
        for _ in range(n):
            d = center + random.uniform(-half, half)
            await asyncio.sleep(d)
            try:
                await one(s); res["ok"] += 1
            except Exception as e:
                res[type(e).__name__] += 1; res["delays"].append(round(d, 4))
                try: await one(s)
                except Exception: pass
async def main():
    res = collections.defaultdict(int); res["delays"] = []
    await asyncio.gather(*(worker(res) for _ in range(16)))
    print({k: v for k, v in res.items() if k != "delays"}, "failed at delays:", sorted(res["delays"])[:24])
asyncio.run(main())
