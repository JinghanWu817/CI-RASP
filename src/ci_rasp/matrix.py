"""Matrix designs are inspectable without allocating actual training seeds."""

from itertools import product
from .formats import FORMATS
from .policy import study, stream


def cells(phase):
    g = study()["grid"]
    if phase in ("W", "V", "A"):
        for l, pe in product(g["depths"], g["position"]):
            yield l, pe, "mix"
    if phase in ("W", "V", "B"):
        for fmt in FORMATS:
            yield 4, "rope", fmt
    if phase == "O":
        yield 4, "rope", "mix"
        yield 4, "nope", "mix"


def specs(phase, selected=None):
    c = study()
    if phase not in c["blocks"]:
        raise ValueError("Unknown matrix")
    for b in range(c["blocks"][phase]):
        for d, p, f in cells(phase):
            for wd in c["grid"]["warm_wd"] if phase == "W" else [selected]:
                label = f"{phase}{b+1:02d}-L{d}-{p}-{f}"
                if phase == "W":
                    label += f"-wd{wd:g}"
                yield dict(
                    id=label,
                    block=b,
                    phase=phase,
                    depth=d,
                    pe=p,
                    fmt=f,
                    wd=wd,
                    warm_steps=c["warm_steps"],
                    joint_steps=(
                        0 if phase == "W" else c["mixed_steps" if f == "mix" else "single_steps"]
                    ),
                    order=phase not in ("W", "O"),
                )


def jobs(phase, key, wd=None):
    from .storage import fingerprint

    if phase != "W" and wd not in study()["grid"]["warm_wd"]:
        raise ValueError("A globally selected weight decay is required")
    for j in specs(phase, wd):
        family = phase if phase in ("W", "V") else "formal"
        j["seed"] = stream(key, f"{family}/{j['block']}")
        j["signature"] = fingerprint(j)
        yield j


def describe():
    report = {}
    for stage in study()["blocks"]:
        tasks = list(specs(stage))
        report[stage] = {
            "tasks": len(tasks),
            "new_initializations": len(tasks) if stage != "O" else 0,
            "joint_updates": sum(t["joint_steps"] for t in tasks),
        }
    return report
