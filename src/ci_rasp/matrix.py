"""Ten paired seeds. Only four-layer RoPE parents also feed single-format readers."""

from itertools import product
from .formats import FORMATS
from .policy import study
from .storage import fingerprint

STAGES = ("P", "A", "B")
COUNTS = {"P": 80, "A": 80, "B": 80}


def cells(phase):
    grid = study()["grid"]
    if phase in ("P", "A"):
        yield from product(grid["depths"], grid["position"], ["mix"])
    elif phase == "B":
        yield from product([grid["single_depth"]], ["rope"], FORMATS)
    else:
        raise ValueError("Unknown shared study phase")


def specs(phase, selected=None, tau=None):
    cfg = study()
    wd, steps = cfg["binding_design"]["wd"], cfg["warm_steps"]
    if selected not in (None, wd) or tau not in (None, steps):
        raise ValueError("The common prefix is fixed")
    for b, (depth, pe, fmt) in product(range(cfg["blocks"][phase]), cells(phase)):
        parent = phase == "P"
        yield dict(
            id=f"{phase}{b+1:02d}-L{depth}-{pe}-{fmt}",
            block=b,
            phase=phase,
            depth=depth,
            pe=pe,
            fmt=fmt,
            wd=wd,
            tau=steps,
            order=not parent,
            mode="fixed" if parent else "fork",
            warm_steps=steps if parent else 0,
            joint_steps=0 if parent else cfg["mixed_steps" if phase == "A" else "single_steps"],
        )


def jobs(phase, wd=None, tau=None):
    seeds = study()["seeds"]["formal"]
    for j in specs(phase, wd, tau):
        yield dict(j, seed=seeds[j["block"]])


def parent_key(job):
    return job["seed"], job["depth"], job["pe"]


def assigned(phase, bank_hash, release, parents=None):
    """Bind a job to the exact dataset, release and, for either arm, its prefix."""
    result = []
    for j in jobs(phase):
        if phase != "P":
            p, digest = parents[parent_key(j)]
            j.update(parent_id=p["id"], parent_sha256=digest)
        j["signature"] = fingerprint([j, bank_hash, release])
        result.append(j)
    if len(result) != COUNTS[phase] or len({j["id"] for j in result}) != len(result):
        raise ValueError("Incomplete or duplicate job assignments")
    return result


def describe(phases=STAGES):
    report = {}
    for stage in phases:
        tasks = list(specs(stage))
        report[stage] = {
            "tasks": len(tasks),
            "new_initializations": len(tasks) if stage == "P" else 0,
            "warm_updates": sum(t["warm_steps"] for t in tasks),
            "joint_updates": sum(t["joint_steps"] for t in tasks),
        }
    return report
