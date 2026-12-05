"""Single-run reference latencies: send selected sample requests one at a time (no concurrency) and record
TTFT/TPOT, like the organizers' "offline single run" used for SLO thresholds (10x of these).
Pick requests from different books so each one is a cold prefill (no sibling prefix hit).
usage: single_run.py <base_url> <tokenizer> <out.json> [id ...]
"""
import asyncio, json, sys, time
sys.path.insert(0, "client")  # run from the 2627/ repo root, like bench.py
import aiohttp
from transformers import AutoTokenizer
import bench

DEFAULT_IDS = ["en_sum/32/0", "en_sum_next/39/0", "en_sum_blank/48/0", "en_sum/5/0"]


async def main():
    base, tok, out = sys.argv[1:4]
    ids = sys.argv[4:] or DEFAULT_IDS
    tokenizer = AutoTokenizer.from_pretrained(tok)
    reqs = {r["id"]: r for r in bench.build_requests(tokenizer, bench.SEED)}
    res = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for i in ids:
            r = reqs[i]
            await bench.send_request(s, base, "submission", r)
            n = len(tokenizer.encode(r["output"], add_special_tokens=False)) if r["output"] else 0
            ttft = r["first_token"] - r["sent"]
            tpot = (r["done"] - r["first_token"]) / max(1, n - 1)
            rec = {"id": i, "in_tok": r["input_tokens"], "out_tok": n, "ttft_s": round(ttft, 2),
                   "tpot_ms": round(1000 * tpot, 1), "error": r["error"]}
            print(rec, flush=True)
            res.append(rec)
    json.dump(res, open(out, "w"), indent=1)

asyncio.run(main())
