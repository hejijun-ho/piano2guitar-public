"""piano2guitar.

GPU sharing (12-14, classmates' request): never fill a shared card; keep our use to about half. If P2G_MEM_FRACTION is
set (scripts/queues/polite.py sets 0.5 by default), PyTorch's caching allocator in every process that imports p2g is
capped at that fraction of each visible GPU's memory (an over-limit allocation raises OOM instead of growing).
"""
import os

_frac = os.environ.get("P2G_MEM_FRACTION")
if _frac:
    try:
        import torch

        if torch.cuda.is_available():
            for _d in range(torch.cuda.device_count()):
                torch.cuda.set_per_process_memory_fraction(float(_frac), _d)
    except Exception as _e:  # never block a CPU-only import
        print(f"[p2g] could not cap GPU memory at {_frac}: {_e}")
