"""Control physical concurrency without changing the scientific request manifest."""

import os
import tempfile
from pathlib import Path

from .models import GPU_COUNTS, ROOT
from .workflow import fingerprint, load, save

HANDOVER = 75


class AllocationNeeded(InterruptedError):
    """A clean pause for a different scheduler allocation."""


def request(work, count):
    """Publish one persistent operator request. No GPU access or job submission."""
    if (
        not work.is_absolute()
        or work.resolve().is_relative_to(ROOT)
        or work.resolve() != work
        or (work / "run.json").is_symlink()
        or not (work / "run.json").is_file()
    ):
        raise ValueError("Select the existing private RQ3 run directory")
    run = load(work / "run.json")
    if run["workdir"] != str(work) or run["study"] != fingerprint():
        raise ValueError("Workspace or release mismatch")
    if (work / "complete.json").exists():
        raise ValueError("Run already complete")
    dest = work / "gpu-target.json"
    if count == "auto":
        dest.unlink(missing_ok=True)
    else:
        if type(count) is not int or count not in GPU_COUNTS:
            raise ValueError("Use 2, 3, 4 or auto")
        with tempfile.TemporaryDirectory(dir=work) as d:
            staged = Path(d) / "count"
            save(staged, count)
            os.replace(staged, dest)
    print(f"[RQ3] GPU target: {count}. The scheduler controls the allocation.", flush=True)


def target(work, allocated):
    path = work / "gpu-target.json"
    if path.is_symlink():
        raise ValueError("Unsafe GPU target link")
    try:
        n = load(path)
    except FileNotFoundError:
        return allocated
    if type(n) is not int or n not in GPU_COUNTS:
        raise ValueError("Invalid GPU target")
    return n


def active(work, allocated):
    n = target(work, allocated)
    if n > allocated:
        print(
            f"[RQ3] Clean handover: requested {n} GPUs, allocated {allocated}. "
            "Resume the original command in a larger allocation, or set --gpus auto.",
            flush=True,
        )
        raise AllocationNeeded(n)
    return n


def layout(cards, tp):
    """Map frozen shard indices to local workers; keep H4 alternation at the seam."""
    if cards not in GPU_COUNTS or tp not in (1, 2):
        raise ValueError("Unexpected GPU layout")
    if tp == 2:
        return (0, 1) if cards == 4 else (0, 0)
    return {2: (0, 1, 0, 1), 3: (0, 1, 2, 1), 4: (0, 1, 2, 3)}[cards]
