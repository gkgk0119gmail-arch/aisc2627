"""usage: lf_report.py <out.jsonl>  -> per mode: mean score, ratio to the first mode (same server, same requests), worst
per-request ratio to the first mode (the 60 % floor is per request), per kind, identical outputs, summary draft acceptance;
then one line per summary request. (The stored BF16-KV reference run lacks four books, so the first mode is the yardstick.)"""
import json, sys, collections, statistics as S
R = collections.OrderedDict()
for l in open(sys.argv[1]):
    r = json.loads(l)
    if r["score"] is not None: R.setdefault(r["mode"], {})[r["id"]] = r
first = next(iter(R)); base = R[first]
for m, d in R.items():
    ids = [i for i in d if i in base]
    sc = [d[i]["score"] for i in ids]; bs = [base[i]["score"] for i in ids]
    ratios = sorted((d[i]["score"] / base[i]["score"], i) for i in ids if base[i]["score"] > 0)
    kinds = collections.OrderedDict()
    for i in ids: kinds.setdefault(d[i]["kind"], []).append(d[i]["score"])
    same = sum(1 for i in ids if base[i]["output"] == d[i]["output"])
    acc = [d[i]["accept"] for i in ids if d[i]["kind"] == "en_sum"]
    print(f"{m:22s} n={len(ids):3d} mean {S.mean(sc):.4f} / first {S.mean(bs):.4f} = {S.mean(sc)/S.mean(bs):.3f} | worst {ratios[0][0]:.2f} ({ratios[0][1]}) "
          f"2nd {ratios[1][0]:.2f} | " + " ".join(f"{k[7:] or 'sum'} {S.mean(v):.3f}" for k, v in kinds.items())
          + f" | same: {same}/{len(ids)} | sum accept {S.mean(acc):.3f}")
print()
for i in base:
    if base[i]["kind"] != "en_sum": continue
    print(f"{i:16s} " + " | ".join(f"{m.split('+')[-1]:6s} {d[i]['score']:.3f} {d[i]['out_tokens']:4d}t" for m, d in R.items() if i in d)
          + (f" | ref {base[i]['ref']:.3f}" if base[i].get("ref") else ""))
