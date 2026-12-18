"""Paired training blocks for development and confirmation."""

from itertools import product
from .formats import FORMATS
from .policy import study


def cells(phase):
    g = study()["grid"]
    if phase in ("W", "V", "A"):
        for l, pe in product(g["depths"], g["position"]):
            yield l, pe, "mix"
    if phase in ("W", "V", "B", "C"):
        for fmt in FORMATS:
            yield 4, "rope", fmt
    if phase in ("P", "VP"):
        yield 4, "rope", "mix"
    if phase == "O":
        yield 4, "rope", "mix"
        yield 4, "nope", "mix"


def specs(phase, selected=None, tau=None):
    c = study()
    from .rq2.windows import WINDOWS

    if tau is not None and (type(tau) is not int or tau not in WINDOWS):
        raise ValueError("Invalid fixed warm-up step")
    counts = dict(c["blocks"], P=6, C=6, VP=2)
    if phase not in counts:
        raise ValueError("Unknown matrix")
    for b in range(counts[phase]):
        for d, p, f in cells(phase):
            for wd in c["grid"]["warm_wd"] if phase == "W" else [selected]:
                label = f"{phase}{b+1:02d}-L{d}-{p}-{f}"
                if phase == "W":
                    label += f"-wd{wd:g}"
                row = dict(
                    id=label,
                    block=b,
                    phase=phase,
                    depth=d,
                    pe=p,
                    fmt=f,
                    wd=wd,
                    warm_steps=c["warm_steps"],
                    joint_steps=(
                        0
                        if phase in ("W", "P", "VP")
                        else c["mixed_steps" if f == "mix" else "single_steps"]
                    ),
                    order=phase not in ("W", "O", "P", "VP"),
                )
                if phase == "W":
                    row["mode"] = "trace" if f != "mix" or (d, p) == (4, "rope") else "dynamic"
                if tau is not None:
                    row["tau"] = tau
                    if phase == "C":
                        row.update(mode="fork", warm_steps=0)
                    elif phase == "VP":
                        row["mode"] = "trace"
                    elif phase in ("P", "B") or (phase == "V" and f != "mix"):
                        row.update(mode="fixed", warm_steps=tau)
                    else:
                        row["mode"] = "dynamic"
                yield row


def jobs(phase, wd=None, tau=None):
    from .storage import fingerprint

    config = study()
    if phase != "W" and wd not in config["grid"]["warm_wd"]:
        raise ValueError("A globally selected weight decay is required")
    key = "V" if phase == "VP" else phase if phase in ("W", "V") else "formal"
    seeds = config["seeds"][key]
    for j in specs(phase, wd, tau):
        j["seed"] = seeds[j["block"]]
        j["signature"] = fingerprint(j)
        yield j


def describe(phases=None):
    report = {}
    for stage in phases or study()["blocks"]:
        tasks = list(specs(stage))
        report[stage] = {
            "tasks": len(tasks),
            "new_initializations": len(tasks) if stage not in ("C", "O") else 0,
            "joint_updates": sum(t["joint_steps"] for t in tasks),
        }
    return report
