"""AISC_FINE_HITS: let siblings of a computed book resume at the shared-prefix junction, not at the block floor.

With `--prefix-match-unit 64` the engine can resume a request inside a 1088-token cache block, but every request
registers exactly ONE sub-block resume point: the last 64-token boundary of its own prompt (attention:
`FullAttentionManager._cache_partial_tail_block`, "intermediate hash boundaries inside the same cache block are
intentionally skipped"; recurrent state: the checkpoint the scheduler stops at). A sibling shares the book but not
the question, so that point is usable only if the first request's question does not cross a 64-token boundary
(P % 64 + question tokens < 64, P = end of the shared text). Otherwise the sibling falls back to the last full
block and recomputes P % 1088 tokens -- every sibling of that book, every time (traced on the sample: books 14, 48,
134, 147 resume at the block floor and take 0.35-0.85 s instead of 0.2-0.27 s; the last request of the run is one).

vLLM already has the remedy (`--enable-mamba-shared-prefix-checkpoint`): when the attention groups match further
than the recurrent-state group, the difference is reported as a shared-prefix junction, the scheduler ends a chunk
there and the state at the junction is cached for the following siblings. It never triggers here because the
attention group cannot match further either: it only knows the first request's tail boundary.

This patch registers the remaining 64-token boundaries of the last blocks of the prompt for the attention groups.
Attention KV is append-only, so a block that holds the KV of tokens [block start, tail) holds, for every boundary b
inside it, exactly the KV of the prefix ending at b: the extra entries are lookup keys onto existing blocks, nothing
is copied or computed. Effects:
  - first sibling: attention matches up to floor64(P), recurrent state only to the block floor -> junction detected
    -> it stops at the junction and caches the state there (existing upstream code path);
  - later siblings resume at floor64(P) and compute only the question.
A junction that would save less than AISC_FINE_MIN_GAIN tokens (default 128) is suppressed: stopping a chunk costs
an engine step (~60 ms here), more than recomputing 64 tokens.

Exactness: a hit at an interior boundary goes through the same copy-on-write path as the hits at a prompt tail that
the engine produces today; an entry is only registered for a boundary the request has already been scheduled to
compute, on the block the request itself reads at that position.
"""
import collections
import os


def enable(_log):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    SPAN = int(os.environ.get("AISC_FINE_SPAN", "1088"))          # how far back from the prompt tail to register
    MIN_GAIN = int(os.environ.get("AISC_FINE_MIN_GAIN", "128"))
    orig_tail = FullAttentionManager._cache_partial_tail_block
    orig_hit = Scheduler._get_local_prefix_cache_hit
    done = collections.OrderedDict()      # (manager id, request id) -> highest boundary registered so far
    st = {"broken": False, "entries": 0, "reqs": 0, "junctions": 0, "suppressed": 0}

    def _cache_partial_tail_block(self, request, num_tokens):
        orig_tail(self, request, num_tokens)
        if st["broken"]:
            return
        try:
            hbs = self.block_pool.hash_block_size
            bs = self.block_size
            if bs == hbs or bs % hbs:
                return
            limit = request.num_prompt_tokens if self.use_eagle else request.num_prompt_tokens - 1
            tail = min(limit // hbs, len(request.block_hashes)) * hbs      # the boundary upstream registers
            key = (id(self), request.request_id)
            top = min(tail - hbs, num_tokens // hbs * hbs)                # highest boundary to add at this point
            low = done.get(key)
            if low is None:
                low = max(tail - SPAN, hbs) - hbs
                low -= low % hbs
            if top <= low:
                return
            blocks = self.req_to_blocks[request.request_id]
            n = 0
            for b in range(low + hbs, top + 1, hbs):
                if b % bs == 0:
                    continue                                              # a full-block key already covers it
                idx = b // bs
                if idx >= len(blocks) or blocks[idx].is_null:
                    continue
                self.block_pool.cache_partial_block(request=request, block=blocks[idx], num_tokens=b,
                                                    kv_cache_group_id=self.kv_cache_group_id, block_size=bs)
                n += 1
            if key not in done:
                st["reqs"] += 1
            done[key] = top
            done.move_to_end(key)
            while len(done) > 512:
                done.popitem(last=False)
            st["entries"] += n
            if n and st["reqs"] in (1, 2, 10, 100, 1000) and top >= tail - hbs:
                _log("fine_hits: %d interior boundaries registered for %d request tails (last: prompt %d, tail %d)",
                     st["entries"], st["reqs"], request.num_prompt_tokens, tail)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("fine_hits: disabled after error %r; upstream registration only", e)

    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        res = orig_hit(self, request, max_cache_hit_length)
        try:
            blocks, num_local, boundary, diverged = res
            if boundary:
                if boundary - num_local < MIN_GAIN:
                    st["suppressed"] += 1
                    return blocks, num_local, 0, diverged
                st["junctions"] += 1
                if st["junctions"] in (1, 2, 10, 100, 1000):
                    _log("fine_hits: junction #%d at %d (resume %d, prompt %d); %d small junctions suppressed",
                         st["junctions"], boundary, num_local, request.num_prompt_tokens, st["suppressed"])
        except Exception as e:  # noqa: BLE001
            _log("fine_hits: junction filter error %r", e)
        return res

    FullAttentionManager._cache_partial_tail_block = _cache_partial_tail_block
    Scheduler._get_local_prefix_cache_hit = _get_local_prefix_cache_hit
