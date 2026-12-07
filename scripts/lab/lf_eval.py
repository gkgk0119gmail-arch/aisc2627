"""Quality sweep of run-time modes on one lab server (lab_server.sh): for each book and mode -> write the mode file,
reset the prefix cache, send the book's 6 requests one by one, score them with the official scorer.
usage (from samsung_2627/): lf_eval.py <out.jsonl> <books comma> mode1 mode2 ...   (mode = '+'-joined words, 'base' = empty)"""
import asyncio, sys, time, json, re, urllib.request
sys.path.insert(0, "2627/client")
import aiohttp, bench
from sample_workloads import score
from transformers import AutoTokenizer
BASE = "http://localhost:8011"
MF = "results/labmode/mode"
out_path, books, modes = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
tok = AutoTokenizer.from_pretrained("models/Qwen3.5-9B")
reqs = {r["id"]: r for r in bench.build_requests(tok, bench.SEED)}
ref = {}
for l in open("results/ref_bf16kv_uva/requests.jsonl"):
    r = json.loads(l); ref[r["id"]] = r["score"]
def metrics():
    t = urllib.request.urlopen(BASE + "/metrics").read().decode(); m = {}
    for name in ("spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens"):
        x = re.findall(r"^vllm:%s(?:_total)?\{[^}]*\} ([0-9.e+]+)" % name, t, re.M); m[name] = float(x[0]) if x else -1
    return m
async def main():
    f = open(out_path, "a")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for b in books:
            ids = [i for i in reqs if i.split("/")[1] == b]
            for m in modes:
                open(MF, "w").write("" if m == "base" else " ".join(m.split("+"))); time.sleep(1.2)
                urllib.request.urlopen(urllib.request.Request(BASE + "/reset_prefix_cache", method="POST")).read(); time.sleep(0.5)
                line = f"book {b:>4} {m:22s}"
                for rid in ids:
                    r = dict(reqs[rid]); m0 = metrics()
                    await bench.send_request(s, BASE, "submission", r)
                    m1 = metrics()
                    sc = None if r["error"] else score(r["kind"], r["output"], r["gold"])
                    acc = (m1["spec_decode_num_accepted_tokens"] - m0["spec_decode_num_accepted_tokens"]) / max(1, m1["spec_decode_num_draft_tokens"] - m0["spec_decode_num_draft_tokens"])
                    rec = dict(mode=m, id=rid, kind=r["kind"], score=sc, ref=ref.get(rid), ttft=r["first_token"] - r["sent"] if r["first_token"] else None,
                               out_tokens=len(tok(r["output"] or "")["input_ids"]), accept=acc, error=r["error"], output=r["output"])
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    line += f" | {r['kind'][7:] or 'sum':5s} {sc if sc is None else round(sc, 3)} ({round(ref.get(rid) or 0, 3)})"
                print(line, flush=True)
asyncio.run(main())
