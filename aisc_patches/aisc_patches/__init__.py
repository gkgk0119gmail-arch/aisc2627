"""vLLM general plugin: runtime patches, each enabled by an env var.

AISC_EMBED_UVA=1  Keep the Qwen3.5 input embedding table (248320x4096 BF16, ~1.9 GiB) in pinned host
                  memory and let the embedding lookup read it via a UVA device view (zero-copy). This is
                  the same mechanism as vLLM's `--cpu-offload-gb` (UVAOffloader), applied to the
                  embedding only. Weights stay BF16; numerics are unchanged (a row gather).
AISC_FORCE_PSI=1  Make `--prefill-schedule-interval N` work under backlog: vLLM 0.34 disables the interval once a
                  release step cannot drain the waiting queue (prefill_capacity_bound), which is exactly the
                  overloaded case where decodes need protecting. We clear that flag before every schedule().
AISC_DECODE_CAP=N While any running request is decoding, cap the tokens scheduled per step to N
                  (prefill chunks get smaller), so decode steps are not stretched by long prefill
                  chunks (TPOT SLO). With no decodes running, the full max-num-batched-tokens is used.
"""
import os
import sys


def _log(msg, *args):
    # vLLM reconfigures logging in worker processes; print to stderr so messages always show up.
    print("[aisc] " + (msg % args if args else msg), file=sys.stderr, flush=True)

_done = False


def _embed_uva():
    import torch
    from vllm.model_executor.model_loader import base_loader
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # Hook after the whole model is loaded (robust to how sub-modules load their weights).
    orig_load_model = base_loader.BaseModelLoader.load_model

    def load_model(self, *args, **kwargs):
        model = orig_load_model(self, *args, **kwargs)
        for name, mod in model.named_modules():
            if not name.endswith("embed_tokens"):
                continue
            p = getattr(mod, "weight", None)
            if p is None or p.device.type != "cuda":
                _log("%s not on cuda (%s); UVA skipped", name, None if p is None else p.device)
                continue
            cpu = torch.empty(p.shape, dtype=p.dtype, device="cpu").pin_memory()
            cpu.copy_(p.data)
            p.data = get_accelerator_view_from_cpu_tensor(cpu)
            p._vllm_is_uva_offloaded = True
            _log("%s %s moved to pinned host memory (UVA view), %.2f GiB", name, tuple(p.shape),
                 cpu.numel() * cpu.element_size() / 2**30)
        torch.cuda.empty_cache()
        return model

    base_loader.BaseModelLoader.load_model = load_model


def _decode_cap(cap):
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        full = self.max_num_scheduled_tokens
        n_dec = sum(1 for r in self.running if r.num_output_tokens > 0)
        if n_dec:
            self.max_num_scheduled_tokens = min(full, cap + n_dec)
        try:
            return orig_schedule(self, *args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = full

    Scheduler.schedule = schedule


def _force_psi():
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        self.prefill_capacity_bound = False
        return orig_schedule(self, *args, **kwargs)

    Scheduler.schedule = schedule


def register():
    global _done
    if _done:
        return
    _done = True
    if os.environ.get("AISC_EMBED_UVA") == "1":
        _embed_uva()
        _log("patch enabled: AISC_EMBED_UVA")
    if os.environ.get("AISC_FORCE_PSI") == "1":
        _force_psi()
        _log("patch enabled: AISC_FORCE_PSI")
    cap = int(os.environ.get("AISC_DECODE_CAP", "0"))
    if cap > 0:
        _decode_cap(cap)
        _log("patch enabled: AISC_DECODE_CAP=%d", cap)
