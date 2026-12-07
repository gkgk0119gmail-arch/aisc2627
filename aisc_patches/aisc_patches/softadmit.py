"""AISC_SOFT_ADMIT=1 — EXPERIMENTAL (not shipped): start the next cold book before its whole prompt fits.

Upstream admits a waiting request only if its *whole* prompt fits into the free KV blocks
(scheduler_reserve_full_isl). With a pool of ~1.1-1.4 long books this means: while requests on book A are still
decoding, a cold book B with len(A) + len(B) > pool waits, and the engine runs decode-only steps although most of
B's prefill would fit into the blocks that are free right now (S2: six of ten books wait 25-36 s, ~16 % of the run).

This patch admits the head-of-queue request in that situation ("soft") and lets it prefill into the free blocks.
Its own allocations cannot fail: before every schedule() it is held back for that step
(request.next_decode_eligible_step) unless its next chunk leaves `reserve` blocks free, where
  reserve = blocks every other running request still needs to reach prompt + max_tokens
            + blocks parked KV loads are relying on (+ AISC_SOFT_HEADROOM blocks for siblings that arrive meanwhile).
While it is unfinished, new admissions must fit next to that reserve too, so that the running decoders do not run
out of blocks either (upstream would then preempt the newest running request). Rules that keep it live:
  - at most one soft request, created only when no other request is still prefilling;
  - requests that already hold blocks (finished KV loads) are never refused by this patch;
  - when the soft request is the only running one, it runs without headroom and nothing is refused.
If it is preempted anyway it re-enters through upstream's gate (never soft again).
Results are unchanged (scheduling only). Any error disables the patch for good and releases the held request.
"""
import os

from . import _log, lab_mode


def enable():
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    # Units are KV blocks. For this hybrid model one block = 1088 tokens (the linear-attention state interval), so the
    # production pool is only ~267 blocks; a sibling (cached prefix) needs ~4-6 blocks of its own incl. its output.
    HEADROOM = int(os.environ.get("AISC_SOFT_HEADROOM", "16"))       # blocks kept free for arriving siblings
    MIN_ROOM = int(os.environ.get("AISC_SOFT_MIN_ROOM", "32"))       # do not start unless this many blocks are usable
    st = {"sched": None, "soft": None, "broken": False, "in_sched": False, "reserve": 0, "decoders": 0, "alone": False, "bs": 0,
          "n": 0, "held": 0, "ran": 0, "denied": 0}

    orig_schedule = Scheduler.schedule
    orig_alloc = KVCacheManager.allocate_slots

    def blocks_to_hold(sched, r, num_tokens):
        """Blocks request r still has to allocate to hold num_tokens tokens (all KV groups)."""
        km = sched.kv_cache_manager
        num_tokens = min(num_tokens, sched.max_model_len)
        return km.coordinator.get_num_blocks_to_allocate(
            request_id=r.request_id, num_tokens=num_tokens,
            new_computed_blocks=km.empty_kv_cache_blocks.blocks, num_encoder_tokens=0,
            total_computed_tokens=r.num_computed_tokens, num_local_computed_tokens=r.num_computed_tokens,
            num_tokens_main_model=num_tokens, prefill_end=max(r.num_prompt_tokens, r.num_tokens - 1),
            apply_admission_cap=True)       # True = the side-effect-free variant (False records Mamba checkpoints)

    def full_need(sched, r):
        spec = 1 + sched.num_spec_tokens + sched.num_lookahead_tokens if sched.num_spec_tokens else 1
        return blocks_to_hold(sched, r, r.num_prompt_tokens + (r.max_tokens or 0) + spec) + 2

    def out_blocks(request):
        bs = st["bs"]
        if not bs:
            bs = st["bs"] = min(m.block_size for m in st["sched"].kv_cache_manager.coordinator.single_type_managers)
        return -(-((request.max_tokens or 0) + 4) // bs) + 3     # output growth + per-group slack

    def release(reason):
        b = st["soft"]
        if b is not None:
            b.next_decode_eligible_step = 0
            st["soft"] = None
            try:
                if st["n"] <= 20 or st["n"] % 50 == 0:
                    _log("soft: #%d %s (%d prompt tokens; held %d steps, ran %d)", st["n"], reason,
                         b.num_prompt_tokens, st["held"], st["ran"])
            except Exception:  # noqa: BLE001
                pass

    def pre(sched):
        b = st["soft"]
        if b is not None:
            if b.status != RequestStatus.RUNNING:
                release("left the running set (%s)" % b.status.name)
            elif b.num_computed_tokens >= b.num_prompt_tokens:
                release("prefill complete")
        b = st["soft"]
        others = 0
        need_others = 0
        for r in sched.running:
            if r is not b:
                others += 1
                need_others += full_need(sched, r)
        st["decoders"] = need_others                       # what the other running requests still need
        st["reserve"] = need_others + sched._parked_reserved_blocks
        st["alone"] = b is not None and others == 0
        if b is None:
            return
        free = sched.kv_cache_manager.block_pool.get_num_free_blocks()
        chunk = min(sched.max_num_scheduled_tokens, b.num_prompt_tokens - b.num_computed_tokens)
        need = blocks_to_hold(sched, b, b.num_computed_tokens + chunk + sched.num_lookahead_tokens) + 1
        # alone: nothing to protect -> let upstream's own allocation decide (keeps the request live in any pool)
        if not st["alone"] and free - need < st["reserve"] + HEADROOM:
            b.next_decode_eligible_step = sched.current_step + 2   # schedule() advances current_step, then tests
            st["held"] += 1
        else:
            b.next_decode_eligible_step = 0
            st["ran"] += 1

    def schedule(self, *a, **kw):
        if st["broken"]:
            return orig_schedule(self, *a, **kw)
        st["sched"] = self
        try:
            pre(self)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("soft: disabled after error %r", e)
            try:
                release("released")
            except Exception:  # noqa: BLE001
                st["soft"] = None
        st["in_sched"] = not st["broken"]
        try:
            return orig_schedule(self, *a, **kw)
        finally:
            st["in_sched"] = False

    def gate_need(km, request, kw):
        """The block count upstream's full-sequence gate computes for this admission."""
        ncb = kw.get("new_computed_blocks")
        lst = ncb.blocks if ncb is not None else km.empty_kv_cache_blocks.blocks
        local = request.num_computed_tokens + kw.get("num_new_computed_tokens", 0)
        total = min(local + kw.get("num_external_computed_tokens", 0), km.max_model_len)
        full = min(request.num_tokens, km.max_model_len)
        return km.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id, num_tokens=full, new_computed_blocks=lst,
            num_encoder_tokens=kw.get("num_encoder_tokens", 0), total_computed_tokens=total,
            num_local_computed_tokens=local, num_tokens_main_model=full, apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1))

    def guarded(self, request, num_new_tokens, kw, sched):
        """An admission while a soft request is unfinished: it must leave the running requests' needs intact.
        Returns (handled, result)."""
        if st["alone"]:
            return False, None
        if request.num_computed_tokens > 0 or request in sched._parked_reservations:
            return False, None                             # a block-holder must never be stuck behind us
        plain = (not kw.get("delay_cache_blocks") and not kw.get("num_external_computed_tokens")
                 and not self.retained_hit_group_ids)
        out = out_blocks(request)
        if not plain:
            # KV loads: upstream already keeps the in-flight prefills' needs free; add the decoders' needs
            kw = dict(kw, reserved_blocks=kw.get("reserved_blocks", 0) + st["decoders"] + out)
            return True, orig_alloc(self, request, num_new_tokens, **kw)
        gate = gate_need(self, request, kw)
        free = self.block_pool.get_num_free_blocks()
        if gate + out > free - st["reserve"]:
            st["denied"] += 1
            return True, None
        res = orig_alloc(self, request, num_new_tokens, **kw)
        if res is not None:
            # several siblings can be admitted in one schedule(): count what this one still needs
            taken = free - self.block_pool.get_num_free_blocks()
            grow = max(gate + out - taken, 0)
            st["reserve"] += grow
            st["decoders"] += grow
        return True, res

    def allocate_slots(self, request, num_new_tokens, *a, **kw):
        if st["broken"] or not st["in_sched"] or a or not kw.get("full_sequence_must_fit"):
            return orig_alloc(self, request, num_new_tokens, *a, **kw)
        sched = st["sched"]
        if st["soft"] is not None:
            try:
                handled, res = guarded(self, request, num_new_tokens, kw, sched)
            except Exception as e:  # noqa: BLE001
                st["broken"] = True
                _log("soft: disabled after gate error %r", e)
                release("released")
                return None                                # nothing was allocated; upstream retries next step
            if handled:
                return res
            return orig_alloc(self, request, num_new_tokens, **kw)
        out = orig_alloc(self, request, num_new_tokens, **kw)
        if out is not None:
            return out
        try:
            m = lab_mode()                                   # development: mode word "soft" switches it per request
            ok = ((m is None or "soft" in m)
                  and not kw.get("delay_cache_blocks") and not kw.get("num_external_computed_tokens")
                  and not self.retained_hit_group_ids
                  and request.status == RequestStatus.WAITING and request.num_computed_tokens == 0
                  and request not in sched._parked_reservations
                  and len(sched.running) > 0
                  and all(r.num_computed_tokens >= r.num_prompt_tokens for r in sched.running))
            if ok:
                free = self.block_pool.get_num_free_blocks()
                reserve = st["reserve"] + HEADROOM
                ok = free - reserve >= MIN_ROOM
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("soft: disabled after admission error %r", e)
            return None
        if not ok:
            st["skips"] = st.get("skips", 0) + 1
            if os.environ.get("AISC_SOFT_DEBUG") == "1" and st["skips"] in (1, 2, 3, 10, 100, 1000):
                try:
                    _log("soft: debug skip #%d: status %s computed %d parked %s running %s free %d reserve %d mode %s",
                         st["skips"], request.status.name, request.num_computed_tokens,
                         request in sched._parked_reservations,
                         [(r.num_computed_tokens, r.num_prompt_tokens) for r in sched.running],
                         self.block_pool.get_num_free_blocks(), st["reserve"], sorted(lab_mode() or []))
                except Exception as e:  # noqa: BLE001
                    _log("soft: debug failed %r", e)
            return None
        kw2 = dict(kw, full_sequence_must_fit=False, reserved_blocks=kw.get("reserved_blocks", 0) + reserve)
        out = orig_alloc(self, request, num_new_tokens, **kw2)
        if out is None and os.environ.get("AISC_SOFT_DEBUG") == "1":
            st["fails"] = st.get("fails", 0) + 1
            if st["fails"] in (1, 2, 3, 10, 100, 1000):
                _log("soft: debug second allocation failed #%d: free %d reserve %d new tokens %d", st["fails"], free,
                     reserve, num_new_tokens)
        if out is not None:
            st["soft"] = request
            st["n"] += 1
            st["held"] = st["ran"] = 0
            try:
                if st["n"] <= 20 or st["n"] % 50 == 0:
                    _log("soft: #%d admitted early (%d prompt tokens, %d cached; %d blocks free, %d reserved for %d "
                         "running; %d admissions deferred so far)", st["n"], request.num_prompt_tokens,
                         kw.get("num_new_computed_tokens", 0), free, reserve, len(sched.running), st["denied"])
            except Exception:  # noqa: BLE001
                pass
        return out

    Scheduler.schedule = schedule
    KVCacheManager.allocate_slots = allocate_slots
