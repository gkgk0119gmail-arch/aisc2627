"""AISC_LOAD_ROOM (blocks, default 8; 0 = off) - keep room next to host-store loads that are parked.

Found 2026-12-18 (EXPERIMENTS.md, `repro3` / `repro4`): the server stalled for good with nothing running. Upstream
admits an asynchronous host-store load only if it fits into (free blocks - blocks the other in-flight requests still
need). For a load that is parked (blocks held, KV still arriving) that need is counted as 0 at admission time, but
once the load has arrived the request needs 3 more blocks to run its last tokens. Measured case: a 185k-token load
held 177 blocks, 75 were free, a 73.7k-token load needing 74 was admitted next to it (75 - 1 >= 74), 1 block was
left, neither request could start, and no running request existed to free blocks:
  alloc FAIL st=WAITING nct=185024 ntok=185037 free 1->1 remaining=3 parked={'b09119aa': 3, '9a20d14b': 0}

Rule: while at least one load is parked, every admission that asks for the in-flight reservation must also leave
AISC_LOAD_ROOM blocks per parked load, plus the same amount for itself. Nothing changes while no load is parked.
Scheduling only; results are unchanged. Any error disables the rule for good.
"""
import os


def enable(_log):
    room = int(os.environ.get("AISC_LOAD_ROOM", "8") or 0)
    if room <= 0:
        return False
    from vllm.v1.core.sched.scheduler import Scheduler

    orig = Scheduler._inflight_prefill_reserved_blocks
    st = {"n": 0, "broken": False}

    def reserved(self):
        n = orig(self)
        if st["broken"]:
            return n
        try:
            parked = len(self._parked_reservations)
            if parked:
                st["n"] += 1
                if st["n"] in (1, 1000, 100000):
                    _log("load_room: active (call #%d, %d parked, upstream reservation %d + %d)", st["n"], parked, n,
                         room * (parked + 1))
                return n + room * (parked + 1)
        except Exception as e:  # noqa: BLE001
            st["broken"] = True
            _log("load_room: disabled after error %r", e)
        return n

    Scheduler._inflight_prefill_reserved_blocks = reserved
    return True
