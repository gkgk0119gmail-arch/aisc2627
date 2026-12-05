"""Print the sample workload's per-request input length, arrival offset, and per-book prefix sharing (no server needed)."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "2627/client"))
from transformers import AutoTokenizer
import bench

tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models/Qwen3.5-9B"))
reqs = bench.build_requests(tok, bench.SEED)
print(f"{'seq':>3} {'id':<22}{'in_tok':>8}{'max_out':>8}{'arrive_s':>9}")
for r in reqs:
    print(f"{r['seq']:>3} {r['id']:<22}{r['input_tokens']:>8}{r['max_tokens']:>8}{r['offset']:>9.1f}")
ins = [r["input_tokens"] for r in reqs]
print(f"\ninput tokens: min {min(ins)} max {max(ins)} mean {sum(ins)/len(ins):.0f} total {sum(ins)}")
print(f"last arrival: {reqs[-1]['offset']:.1f}s")
# shared prefix per book (common prefix of token ids)
by = {}
for r in reqs:
    by.setdefault(r["ref"], []).append(tok.encode(r["prompt"], add_special_tokens=False))
for ref, ids in by.items():
    n = min(len(x) for x in ids)
    k = next((i for i in range(n) if len({x[i] for x in ids}) > 1), n)
    print(f"book {ref}: {len(ids)} reqs, common prefix {k} tok, unique suffix ~{max(len(x) for x in ids) - k}")
