# Scenario set (run each candidate through these; local 3090 → use TIME_SCALE to approximate A100 load)

| id | purpose | env for bench.sh | pass criteria |
|---|---|---|---|
| S1 sample | the official sample at A100-equivalent load | `TIME_SCALE=3` | 0 err, acc ratio ≥0.95 & all ≥0.6 vs ref, TTFT/TPOT ≤10× single, req/s near 0.108 |
| S2 2× load | arrivals twice as dense | `TIME_SCALE=1.5` | 0 err, SLO holds, higher normalized req/s than S1 |
| S3 3× load | find the breaking point | `TIME_SCALE=1` | report where SLO breaks |
| S4 interleaved | siblings of all 10 books interleaved → every book live at once, prefix cache thrashes | `TIME_SCALE=3 ORDER=interleave` | 0 err, SLO; measures eviction policy quality |
| S5 long books | books in the 212–262k range | `TIME_SCALE=3 BOOKS=35,25,128,141,30,14,43,5,86,147` | **no HTTP 400**, 0 err, SLO |
| S6 burst | 12 requests at t=0 then Poisson | `TIME_SCALE=3 BURST=12` | 0 err, SLO (TTFT tail), admission behaviour |
| S7 many short books | 15 books ≤100k at double rate | `TIME_SCALE=3 RATE=0.2 BOOKS=71,134,122,106,133,62,67,32,65,126,79,39,18,123,95` | 0 err, SLO, req/s |

Reference accuracy for non-sample books: run the BF16 reference config once per new scenario (slow, UVA weight offload) or compare FP8 vs FP8-with-change only.
Single-run thresholds (SLO) come from `SINGLE=1` on the same image.
