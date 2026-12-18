"""AISC_PRUNE: training-free selection of the prompt text before the model sees it (before layer 0).

Allowed by the organizers (Q&A answer of 2026-12-16 16:39 KST: "Prefill 입력 단계의 Training-free 토큰 선택/압축
(Pre-Layer-0 Token Pruning) ... 허용됩니다"; dropping tokens inside the model is not allowed and is not done here).
No model, no learned component, nothing specific to a book: the whole original prompt is analysed as text, and the
prompt that is tokenized is the original with some blocks of its long middle part left out. Nothing is added,
reordered or rewritten; the beginning (system text, instruction, start of the document) and the end (end of the
document, the task) are always kept verbatim.

What is kept of the middle part ("body"), in the original order:

  (mode "pre": no skeleton - the beginning of the body up to the budget is kept, so the kept text is a prefix of
            the complete prompt and its KV blocks are the ones a request with the complete prompt computes anyway.)
  skeleton  an even selection over the whole body: the body is cut into blocks of about BLOCK characters at line /
            sentence ends, grouped into strata, and of every stratum the blocks with the highest salience are kept
            (mode "sal": mentions of the document's frequent proper names; mode "uni": evenly spaced blocks, no
            scoring). It depends on the document only, so requests about one document share it (prefix cache).
  focus     on top of the skeleton, the places that the end of the prompt quotes: a word 3-gram of the last TAIL
            characters that occurs at most MAXCNT times in the body marks its positions; marks worth SPOT within
            300 characters are a quoted place. A long quote (worth STRONG or more) is kept with FOCUS characters on
            both sides, a short one with the blocks it lies in. This is what a question about a passage needs.

Budget: skeleton = max(RATIO x body, FLOOR) characters, focus at most FOCUS_SHARE of that in addition; prompts
shorter than MIN characters are not touched.

Task that points at places of the document: the task is the text after the last "\n\nTask:" of the prompt end, or
else its last paragraph. If that text itself quotes the document (same test as above, on the task text alone), the
request is about those places and not about the document as a whole: the skeleton shrinks to
max(QRATIO x body, QFLOOR) and every quoted place keeps at least QPAD characters on both sides. Without such
quotes (a summary, an open question) the full skeleton is used.

AISC_PRUNE_ONLY=sum (cand49): the selection is applied only to a request whose task is a plain summary of the whole
document (a short task text that starts with "Summarize ..." / "Write a summary ..." and quotes nothing); every other
request is passed complete and unchanged. Reason: the evaluation of v0.14.0 (2026-12-18) passed the per-request
accuracy floor for only ~30 % of the requests although the public sample tasks passed locally - the organizers'
sample file says its questions are not the evaluated ones, so a selection can only be trusted for the one task that
is about the document as a whole.

Environment: AISC_PRUNE=<ratio> (0 or unset = off), AISC_PRUNE_MODE=sal|uni, AISC_PRUNE_MIN, AISC_PRUNE_FLOOR,
AISC_PRUNE_HEAD, AISC_PRUNE_TAIL, AISC_PRUNE_BLOCK, AISC_PRUNE_STRATUM, AISC_PRUNE_FOCUS, AISC_PRUNE_ONLY,
AISC_PRUNE_LOG=1.
"""
import bisect
import collections
import math
import os
import re
import time

WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
LINE_END = re.compile(r"\n+")
SENT_END = re.compile(r'(?<=[.!?]["”’\')]) +|(?<=[.!?]) +')
SPECIAL = re.compile(r"<\|[^|>\n]{1,40}\|>|</?think>")       # chat template markers are not text
NAME = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]{2,}")
SUMMARY_TASK = re.compile(r"(?:please\s+)?(?:summari[sz]e|(?:write|give|provide|produce)\s+(?:me\s+)?(?:a|an|the)\s+"
                          r"(?:\w+\s+){0,2}summary)\b", re.I)


PARTIAL = re.compile(r"\b(?:chapters?|parts?|sections?|scenes?|acts?|pages?|paragraphs?|passages?|sentences?|lines?|"
                     r"characters?|first|second|third|last|final|beginning|ending|end|middle|half|after|before|between|"
                     r"until|when|where|why|how|who|whom|whose|which|what|only|except|about|regarding|concerning|"
                     r"focus\w*|role|relationship)\b", re.I)


def is_summary_task(task):
    """A plain request for a summary of the whole document: short, starts with the request, quotes nothing and names
    no part, person or aspect of the document."""
    t = SPECIAL.sub(" ", task).strip()
    return (len(t) <= 240 and '"' not in t and "\u201c" not in t and "____" not in t and "?" not in t
            and bool(SUMMARY_TASK.match(t)) and not PARTIAL.search(t))


class Config:
    def __init__(self, env=os.environ):
        g = env.get
        self.ratio = float(g("AISC_PRUNE", "0") or 0)
        self.mode = g("AISC_PRUNE_MODE", "sal")
        self.min_chars = int(g("AISC_PRUNE_MIN", "130000"))       # ~30k tokens
        self.floor = int(g("AISC_PRUNE_FLOOR", "100000"))         # ~24k tokens of body are always kept
        self.head = int(g("AISC_PRUNE_HEAD", "6000"))
        self.tail = int(g("AISC_PRUNE_TAIL", "3000"))
        self.block = int(g("AISC_PRUNE_BLOCK", "1200"))
        self.stratum = int(g("AISC_PRUNE_STRATUM", "2"))          # blocks kept per stratum
        self.focus = int(g("AISC_PRUNE_FOCUS", "3000"))           # characters kept on each side of a quoted place
        self.maxcnt = int(g("AISC_PRUNE_MAXCNT", "3"))
        self.focus_share = float(g("AISC_PRUNE_FOCUS_SHARE", "0.5"))
        self.spot = float(g("AISC_PRUNE_SPOT", "2.0"))            # marks (weighted) within 300 characters = a quote
        self.strong = float(g("AISC_PRUNE_STRONG", "5.0"))        # a long quote: kept with its surroundings
        self.qratio = float(g("AISC_PRUNE_QRATIO", "0.06"))       # skeleton of a request whose task quotes the document
        self.qfloor = int(g("AISC_PRUNE_QFLOOR", "24000"))
        self.qpad = int(g("AISC_PRUNE_QPAD", "1500"))
        self.qspot = float(g("AISC_PRUNE_QSPOT", "1.5"))          # quote test on the task text alone
        self.only = g("AISC_PRUNE_ONLY", "")                      # "sum": plain summary tasks only
        self.log = g("AISC_PRUNE_LOG", "0") == "1"


def _blocks(body, size):
    """Cut `body` into consecutive slices of about `size` characters ending at a line end (or a sentence end inside
    a long line). Returns the list of end offsets; slices cover the body completely."""
    ends, last = [], 0
    for m in LINE_END.finditer(body):
        e = m.end()
        while e - last > 2 * size:                     # a very long line: cut it at sentence ends
            cut = None
            for s in SENT_END.finditer(body, last + size, min(e, last + 2 * size)):
                cut = s.end()
                break
            if cut is None:
                cut = last + size
                sp = body.find(" ", cut, min(e, cut + 200))
                cut = sp + 1 if sp >= 0 else cut
            ends.append(cut)
            last = cut
        if e - last >= size:
            ends.append(e)
            last = e
    n = len(body)
    while n - last > 2 * size:
        cut = None
        for s in SENT_END.finditer(body, last + size, min(n, last + 2 * size)):
            cut = s.end()
            break
        if cut is None:
            cut = last + size
            sp = body.find(" ", cut, min(n, cut + 200))
            cut = sp + 1 if sp >= 0 else cut
        ends.append(cut)
        last = cut
    if last < n:
        ends.append(n)
    return ends


def _body_words(body):
    words, pos = [], []
    for m in WORD.finditer(body):
        words.append(m.group().lower())
        pos.append(m.start())
    return words, pos


def _focus(bw, query, cfg, spot=None):
    """Places of the body that `query` quotes. bw = _body_words(body). -> [(first char, last char, weight)]"""
    spot = cfg.spot if spot is None else spot
    words, pos = bw
    qw = [m.group().lower() for m in WORD.finditer(SPECIAL.sub(" ", query))]
    if len(qw) < 3:
        return []
    grams = set()
    for i in range(len(qw) - 2):
        grams.add((qw[i], qw[i + 1], qw[i + 2]))
    first = {g[0] for g in grams}
    hits = collections.defaultdict(list)                # gram -> body word indices
    for i in range(len(words) - 2):
        if words[i] in first:
            g = (words[i], words[i + 1], words[i + 2])
            if g in grams:
                h = hits[g]
                if len(h) <= cfg.maxcnt:
                    h.append(i)
    marks = []                                          # (char position, weight)
    for g, h in hits.items():
        if len(h) <= cfg.maxcnt:
            w = 1.0 / len(h)
            marks.extend((pos[i], w) for i in h)
    if not marks:
        return []
    marks.sort()
    spots, j, acc = [], 0, 0.0                          # a quoted place = marks worth >= SPOT within 300 characters
    for i, (p, w) in enumerate(marks):
        acc += w
        while marks[j][0] < p - 300:
            acc -= marks[j][1]
            j += 1
        if acc >= spot:
            spots.append((marks[j][0], p, acc))
    merged = []                                         # [start, end, weight]
    for a, b, w in spots:
        if merged and a <= merged[-1][1] + 300:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = max(merged[-1][2], w)
        else:
            merged.append([a, b, w])
    return [tuple(m) for m in merged]


def _task_start(text, lo):
    """Start of the task text inside text[lo:]: after the last "\n\nTask:", else the last paragraph."""
    i = text.rfind("\n\nTask:", lo)
    if i >= 0:
        return i + 2
    end = text.rfind("<|im_end|>")
    end = len(text) if end < lo else end
    i = text.rfind("\n\n", lo, len(text[:end].rstrip()))
    return i + 2 if i >= 0 else len(text)


def select(text, cfg):
    """-> (pruned text, info dict) or (None, reason)."""
    n = len(text)
    if cfg.ratio <= 0 or cfg.ratio >= 1 or n < cfg.min_chars:
        return None, "short"
    h = text.find("\n", cfg.head, cfg.head + 2000)
    h = cfg.head if h < 0 else h + 1
    t = text.rfind("\n", n - cfg.tail - 2000, n - cfg.tail)
    t = n - cfg.tail if t < 0 else t + 1
    if t - h < cfg.floor:
        return None, "short body"
    body = text[h:t]
    ends = _blocks(body, cfg.block)
    starts = [0] + ends[:-1]
    nb = len(ends)
    bw = _body_words(body)
    ts = _task_start(text, t)
    task = text[ts:]
    tfoc = _focus(bw, task, cfg, cfg.qspot)             # places the task itself quotes
    pointed = bool(tfoc) or bool(_focus(_body_words(text[:h] + " \n " + text[t:ts]), task, cfg, cfg.qspot))
    if cfg.only == "sum" and (pointed or not is_summary_task(task)):
        return None, "not a plain summary task"
    if pointed:
        budget = max(int(cfg.qratio * len(body)), cfg.qfloor)
    else:
        budget = max(int(cfg.ratio * len(body)), cfg.floor)
    if budget >= len(body):
        return None, "within floor"
    keep = [False] * nb

    # skeleton: even coverage of the document, independent of the task
    r = budget / len(body)
    if cfg.mode == "pre":                               # the beginning of the document, up to the budget
        used = 0
        for i in range(nb):
            if used + ends[i] - starts[i] > budget:
                break
            keep[i] = True
            used += ends[i] - starts[i]
    elif cfg.mode == "uni":
        acc = 0.5
        for i in range(nb):
            acc += r
            if acc >= 1.0:
                acc -= 1.0
                keep[i] = True
    else:
        names = collections.Counter(NAME.findall(body))
        wgt = {w: math.log(c) for w, c in names.items() if c >= 5}
        k = max(1, cfg.stratum)
        size = max(k + 1, int(round(k / r)))            # blocks per stratum
        acc = 0.0
        for s in range(0, nb, size):
            grp = range(s, min(s + size, nb))
            acc += r * len(grp)
            take = int(acc)
            acc -= take
            if take <= 0:
                continue
            sc = []
            for i in grp:
                seg = body[starts[i]:ends[i]]
                found = NAME.findall(seg)
                v = sum(wgt.get(w, 0.0) for w in set(found)) + 0.25 * sum(1 for w in found if w in wgt)
                sc.append((v / math.sqrt(max(len(seg), 1)), -i))
            for _v, mi in sorted(sc, reverse=True)[:take]:
                keep[-mi] = True

    # focus: places quoted by the end of the prompt, strongest first, up to a share of the budget
    foc = [(a, b, w, max(cfg.focus if w >= cfg.strong else 0, cfg.qpad)) for a, b, w in tfoc]
    if cfg.mode == "pre":
        foc = []                                        # nothing after the kept beginning (except the prompt end)
    elif not pointed:                                   # no clear task text: whatever the prompt end quotes
        foc = [(a, b, w, cfg.focus if w >= cfg.strong else 0) for a, b, w in _focus(bw, text[t:], cfg)]
    cap = max(cfg.focus_share * budget, 60000 if pointed else 0)
    foc_chars = 0
    for a, b, _w, pad in sorted(foc, key=lambda x: -x[2]):
        i0 = bisect.bisect_right(ends, max(0, a - pad))
        i1 = bisect.bisect_left(ends, min(len(body), b + pad))
        for i in range(i0, min(i1, nb - 1) + 1):
            if not keep[i]:
                if foc_chars + ends[i] - starts[i] > cap:
                    break
                keep[i] = True
                foc_chars += ends[i] - starts[i]

    parts, kept = [text[:h]], 0
    for i in range(nb):
        if keep[i]:
            parts.append(body[starts[i]:ends[i]])
            kept += ends[i] - starts[i]
    parts.append(text[t:])
    out = "".join(parts)
    return out, {"chars": n, "kept": len(out), "blocks": nb, "kept_blocks": sum(keep), "focus": len(foc),
                 "focus_chars": foc_chars, "body": len(body), "body_kept": kept, "pointed": pointed}


def enable(log):
    from vllm.renderers.base import BaseRenderer

    from . import recheck

    cfg = Config()
    orig = BaseRenderer._tokenize_prompt
    st = {"n": 0, "broken": False}

    def _tokenize_prompt(self, prompt, params):
        text = prompt.get("prompt") if isinstance(prompt, dict) else None
        if st["broken"] or not isinstance(text, str) or len(text) < cfg.min_chars:
            return orig(self, prompt, params)
        try:
            t0 = time.perf_counter()
            out, info = select(text, cfg)
            if out is not None:
                st["n"] += 1
                if cfg.log or st["n"] in (1, 2, 10, 100, 1000):
                    log("prune: %d -> %d chars (%.0f %%), %d/%d blocks, %s%d quoted places (%d chars), %.0f ms",
                        info["chars"], info["kept"], 100.0 * info["kept"] / info["chars"], info["kept_blocks"],
                        info["blocks"], "task points at " if info["pointed"] else "", info["focus"],
                        info["focus_chars"], (time.perf_counter() - t0) * 1e3)
                whole = prompt
                prompt = dict(prompt)
                prompt["prompt"] = out
                if info["pointed"] and recheck.active():   # a near tie is answered from the complete prompt
                    res = orig(self, prompt, params)
                    recheck.remember(res, lambda: orig(self, whole, params))
                    return res
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            log("prune: disabled after error %r; prompts are passed unchanged", e)
        return orig(self, prompt, params)

    BaseRenderer._tokenize_prompt = _tokenize_prompt
    log("patch enabled: AISC_PRUNE (ratio %.2f, mode %s, floor %d chars, block %d, focus +-%d; pointed tasks: ratio %.2f, "
        "floor %d, pad %d; applied to %s)", cfg.ratio, cfg.mode, cfg.floor, cfg.block, cfg.focus, cfg.qratio, cfg.qfloor,
        cfg.qpad, "plain summary tasks only" if cfg.only == "sum" else "every long prompt")
