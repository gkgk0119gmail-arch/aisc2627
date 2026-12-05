# Paper notes

One file per paper, same template, so the notes can be compared side by side when designing the system.
Context for every note: see `../EXPERIMENTS.md` (model/workload facts) and `../DESIGN.md` (the synthesis).

Template:
- **Problem** the paper solves (1–2 lines)
- **Key idea / mechanism** (how it works, enough detail to implement)
- **Results claimed** (numbers, setting)
- **Applicability to AISC** under our constraints: single A100, 24 GiB cap incl. ~15–17 GiB weights, Qwen3.5-9B hybrid (24 GDN + 8 attention layers), 6 requests per book share a 99.8% prefix, Poisson arrivals, vLLM v0.34.0, 512 GiB host RAM, rules (no model change/quant of weights, no draft model, no response cache, no UVM cap bypass)
- **Concrete action items** (what to change in vLLM / flags / plugin), with expected gain and cost
- **Rule / risk check**
