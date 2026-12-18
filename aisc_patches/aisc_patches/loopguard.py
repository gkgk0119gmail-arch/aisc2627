"""Repetition guard (vLLM logits processor): `--logits-processors aisc_patches.loopguard:LoopGuard`.

A candidate token that would complete an N-gram already present often enough in the request's own generated text is
removed from the candidates, so the next most likely token is taken instead. Rules (AISC_LOOPGUARD, a list of
"N:allowed occurrences", default "6:4,32:1"):
  32:1  a 32-gram may not occur twice: a verbatim loop is cut after 31 repeated tokens; ordinary text is untouched
        (no 32-token repetition in ~3000 loop-free summaries of past runs).
  6:4   a 6-gram may occur at most four times: the summaries that fall into a loop do it by repeating one short
        claim with small variations ("The text is **X** is incorrect. The story is **X** is incorrect ..."), which
        the 32-gram rule alone does not stop. Acts on 2.4 % of loop-free summaries (2.7 tokens each) and on no
        short answer.
Measured by replaying seven looping summaries from inside the loop (EXPERIMENTS.md 2026-12-16 22:30): without a
guard all seven loop again (0.07 - 0.14); 32:1 alone leaves 4 of 7 in the loop at one depth; with 6:4 added all
fourteen replays give a normal summary. Shorter or stricter rules (12:1, 8:1, 8:3, 6:3) were not better, and 5:3
acts on 20 % of ordinary summaries (names of several tokens).
The same rules apply to every request and no request parameter is changed. Only generated tokens are compared (never
the prompt), within the last AISC_LOOPGUARD_WIN (2048) tokens.

Rows follow vLLM's layout under speculative decoding: a request owns one logits row per draft position; row j of a
request sees the committed tokens plus the draft tokens fed at its rows 1..j.
"""
from __future__ import annotations

import os

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor


class LoopGuard(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        import torch

        self.rs = req_states
        spec = os.environ.get("AISC_LOOPGUARD", "") or "6:4,32:1"
        self.rules = sorted((max(int(a), 3), max(int(b or 1), 1)) for a, _, b in (x.partition(":") for x in spec.split(",")))
        self.n = self.rules[0][0]                                   # shortest n-gram
        self.win = max(int(os.environ.get("AISC_LOOPGUARD_WIN", "2048")), 4 * self.rules[-1][0])
        self.ar = torch.arange(self.win, device=req_states.device)
        self.hits = torch.zeros((), dtype=torch.int64, device=req_states.device)
        self.calls = 0
        self.every = int(os.environ.get("AISC_LOOPGUARD_LOG", "2000"))
        self.file = os.environ.get("AISC_LOOPGUARD_FILE")          # development: rules re-read from a file
        self.diag = os.environ.get("AISC_LOOPGUARD_DIAG", "0") == "1"
        self.lab_extra = 0
        self.broken = False
        self.spec = spec
        print(f"[aisc] loopguard: repetition guard on, rules (n-gram, prior occurrences) {self.rules}, window {self.win}", flush=True)

    def add_request(self, req_idx, sampling_params) -> bool:
        return True

    def apply(self, logits, ctx):
        if self.broken:
            return logits
        try:
            return self._apply(logits, ctx)
        except Exception as e:  # noqa: BLE001  a guard must never take the engine down
            self.broken = True
            print(f"[aisc] loopguard: disabled after error {e!r}; logits are passed unchanged", flush=True)
            return logits

    def _apply(self, logits, ctx):
        import torch

        if self.file and self.calls % 8 == 0:
            try:
                spec = open(self.file).read().strip()
                if spec and spec != self.spec:
                    self.spec = spec
                    spec, _, extra = spec.partition("|")           # "|k": the last k prompt tokens count as generated
                    self.lab_extra = int(extra or 0)
                    self.rules = sorted((max(int(a), 3), max(int(b or 1), 1)) for a, _, b in (x.partition(":") for x in spec.split(",")))
                    self.n = self.rules[0][0]
                    print(f"[aisc] loopguard: rules now {self.rules}", flush=True)
            except Exception:  # noqa: BLE001
                pass
        W, rs = self.win, self.rs
        n = self.n
        req = ctx.idx_mapping_np                                    # the bound is padded to the graph's batch size
        gen_ub = ctx.seq_lens_upper_bound_np[:req.shape[0]] - rs.prompt_len.np[req] + self.lab_extra
        if gen_ub.size == 0 or int(gen_ub.max()) < n - 1:
            return logits                                           # nobody has N-1 generated tokens yet
        slot = ctx.expanded_idx_mapping.long()
        lp = ctx.expanded_local_pos.long()
        R = slot.shape[0]
        tl = rs.total_len.gpu[slot].long()                          # committed tokens
        pl = rs.prompt_len.gpu[slot].long() - self.lab_extra
        idx = (tl + lp - W)[:, None] + self.ar[None, :]             # [R, W] sequence positions of the window
        committed = rs.all_token_ids.gpu[slot[:, None], idx.clamp(min=0)].long()
        d = idx - tl[:, None]                                       # >= 0: a draft token of this step
        row0 = torch.arange(R, device=slot.device) - lp
        draft = ctx.input_ids.long()[(row0[:, None] + 1 + d).clamp(0, R - 1)]
        H = torch.where(d >= 0, draft, committed)
        V = logits.shape[1]
        if self.diag:                                               # development: where do out-of-range ids come from
            bad = (H < 0) | (H >= V)
            if bool(bad.any()):
                rows = bad.any(1).nonzero().flatten().tolist()
                print(f"[aisc] loopguard: out-of-range ids in rows {rows} of {R} (logits {tuple(logits.shape)}) req={req.tolist()} "
                      f"slot={slot.tolist()} lp={lp.tolist()} tl={tl.tolist()} pl={pl.tolist()} gen_ub={gen_ub.tolist()} first bad (row, position, id, is draft, count): "
                      f"{[(r, int(idx[r][bad[r]][0]), int(H[r][bad[r]][0]), bool(d[r][bad[r]][0] >= 0), int(bad[r].sum())) for r in rows]}", flush=True)
        # Token ids are used as scatter indices below: an id outside the vocabulary (a row that is padding, or a
        # position that holds no token yet) would trip a device-side assert, which kills the engine (2026-12-18).
        H = H.clamp(0, V - 1)
        valid = idx >= pl[:, None]                                  # generated region
        hit = None
        for n, c in self.rules:
            nw = W - n + 1                                          # windows that have a following token
            U = H.unfold(1, n - 1, 1)[:, :nw]                       # [R, nw, n-1]
            m = (U == H[:, None, W - (n - 1):]).all(-1) & valid[:, :nw] & valid[:, W - (n - 1), None]
            if c > 1:
                m = m & (m.sum(1, keepdim=True) >= c)
            # the token that followed each matching window is excluded
            logits.scatter_add_(1, H[:, n - 1:], torch.where(m, float("-inf"), 0.0).to(logits.dtype))
            hit = m.any(1) if hit is None else hit | m.any(1)
        self.hits += hit.sum()
        self.calls += 1
        if self.every and self.calls % self.every == 0:
            print(f"[aisc] loopguard: {int(self.hits.item())} guarded rows in {self.calls} steps", flush=True)
        return logits
