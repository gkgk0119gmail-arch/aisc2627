"""Run the official client (same request builder, scorer and output files) under a configurable scenario.
Environment variables (all optional; defaults reproduce the official sample exactly):
  TIME_SCALE=k   stretch arrival times by k (rate / k). The local 3090 prefills ~3x slower than the eval A100,
                 so k=3 approximates the eval's load ratio. Normalized req/s = ok / (duration / k).
  RATE=r         arrival rate in req/s before scaling (default 0.1)
  BOOKS=5,14,..  book ids (default: the sample's 10 books)
  NEXT=3 BLANK=2 questions per book
  ORDER=book|interleave|shuffle|withinbook   book: the sample order (6 siblings back to back);
                 interleave: round-robin across books (worst case for prefix reuse: every book is live at once);
                 shuffle: random permutation (seeded);
                 withinbook: book order kept, the 6 siblings of each book shuffled (a next/blank request may
                 arrive before the summary -> tests the Mamba checkpoint position, not book eviction)
  BURST=n        send the first n requests at t=0 (queue build-up), rest Poisson
  TRUNC_CHARS=n  keep only the first n characters of every book (other prompt-length regimes than the sample's
                 100k-250k tokens; the summary gold then no longer matches, compare latency and outputs only)
  ONLY=kind,..   send only the requests of these kinds (en_sum, en_sum_next, en_sum_blank); the questions are
                 generated as usual first, so ids, prompts and golds equal those of the full scenario
  CLIENT_TIMEOUT=s  per-request client timeout in seconds instead of the official 3600 (use 3600 x TIME_SCALE when
                 a stretched run stands for the evaluation, whose clock runs TIME_SCALE times faster for the server)
usage (from the 2627/ repo root): bench_scaled.py <bench.py args>"""
import os, random, sys
sys.path.insert(0, "client")
import bench

k = float(os.environ.get("TIME_SCALE", "1"))
if os.environ.get("CLIENT_TIMEOUT"):
    _ct = bench.aiohttp.ClientTimeout
    _total = float(os.environ["CLIENT_TIMEOUT"])
    bench.aiohttp.ClientTimeout = lambda *a, **kw: _ct(*a, **{**kw, "total": _total})
bench.RATE_RPS = float(os.environ.get("RATE", bench.RATE_RPS)) / k
if os.environ.get("BOOKS"):
    bench.BOOK_IDS = [int(x) for x in os.environ["BOOKS"].split(",")]
bench.NEXT_PER_BOOK = int(os.environ.get("NEXT", bench.NEXT_PER_BOOK))
bench.BLANK_PER_BOOK = int(os.environ.get("BLANK", bench.BLANK_PER_BOOK))
ORDER = os.environ.get("ORDER", "book")
TRUNC = int(os.environ.get("TRUNC_CHARS", "0"))
if TRUNC:
    import sample_workloads as _sw
    _orig_load = _sw.load_books

    def _load_books(ids):
        rows = _orig_load(ids)
        for row in rows:
            row["context"] = row["context"][:TRUNC]
        return rows

    _sw.load_books = _load_books
BURST = int(os.environ.get("BURST", "0"))

_orig_build = bench.build_requests


def build_requests(tokenizer, seed):
    reqs = _orig_build(tokenizer, seed)
    if os.environ.get("ONLY"):
        kinds = set(os.environ["ONLY"].split(","))
        t0 = None
        kept = [r for r in reqs if r["kind"] in kinds]
        for i, r in enumerate(kept):                      # keep the drawn gaps of the first len(kept) arrivals
            r["offset"] = reqs[i]["offset"]
        reqs = kept
    if ORDER == "interleave":
        by_book = {}
        for r in reqs:
            by_book.setdefault(r["ref"], []).append(r)
        order = []
        while any(by_book.values()):
            for b in list(by_book):
                if by_book[b]:
                    order.append(by_book[b].pop(0))
    elif ORDER == "shuffle":
        order = reqs[:]
        random.Random(f"{seed}:order").shuffle(order)
    elif ORDER == "withinbook":
        rng = random.Random(f"{seed}:withinbook")
        by_book = {}
        for r in reqs:
            by_book.setdefault(r["ref"], []).append(r)
        order = []
        for b in by_book:
            grp = by_book[b][:]
            rng.shuffle(grp)
            order.extend(grp)
    else:
        order = reqs
    # re-assign the (already drawn) inter-arrival gaps in the new order
    gaps = [reqs[0]["offset"]] + [reqs[i]["offset"] - reqs[i - 1]["offset"] for i in range(1, len(reqs))]
    t = 0.0
    for i, r in enumerate(order):
        t += gaps[i]
        r["offset"] = 0.0 if i < BURST else t
        r["seq"] = i
    print(f"[scenario] k={k} rate={bench.RATE_RPS * k} books={bench.BOOK_IDS} order={ORDER} burst={BURST} "
          f"n={len(order)} last_arrival={order[-1]['offset']:.1f}s", flush=True)
    return order


bench.build_requests = build_requests
bench.main()
