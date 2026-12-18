"""Descriptive V trajectories only. The training controller decides eligibility."""

from pathlib import Path
from statistics import mean

from ..scoring import FORMATS, frames, learning, rules, score
from ..storage import read


DEPTHS = (2, 3, 4, 6)
RULE = {"rope": "RoPE", "nope": "NoPE"}
MD_PAIRS = ("H", "JI", "A", "JC", "JF")


def _effects(y, register):
    """One paired block of eight mixed jobs on exactly the same panel."""
    effects = {}
    g = {}
    for pe, rule in RULE.items():
        averaged = {f: mean(y[pe, d][f] for d in DEPTHS) for f in FORMATS}
        effects[f"{rule}_direction_gap"] = score(register, averaged, rule)[0]["gap"]
        for f in MD_PAIRS:
            effects[f"{rule}_MD-{f}"] = averaged["MD"] - averaged[f]
        for d in DEPTHS:
            v = y[pe, d]
            bottom = mean(v[k] for k in ("A", "JC", "JF"))
            g[pe, d] = mean(v[k] for k in FORMATS[:5]) - bottom
            prefix = f"{rule}_L{d}"
            effects[prefix + "_G"] = g[pe, d]
            effects[prefix + "_G23"] = mean(v[k] for k in ("H", "JI", "MD")) - bottom
            effects[prefix + "_P4_H-A"] = v["H"] - v["A"]
            effects[prefix + "_P4_interaction"] = v["H"] - v["A"] - v["NH"] + v["N"]
        effects[f"{rule}_P9"] = effects[rule + "_L2_G23"] - effects[rule + "_L3_G23"]
    for d in DEPTHS:
        effects[f"P5_L{d}"] = g["rope", d] - g["nope", d]
    for f in MD_PAIRS:
        effects[f"M01_MD-{f}"] = effects[f"RoPE_MD-{f}"] - effects[f"NoPE_MD-{f}"]
    return effects


def _drift(early, late):
    return dict(
        early=early,
        late=late,
        drift=late - early,
        over_two_pp=abs(late - early) > 0.02 + 1e-12,
        sign_flip=min(early, late) < -1e-9 and max(early, late) > 1e-9,
    )


def _fresh(folder, j, t):
    obj = read(folder / "runs" / j["id"] / "frames" / f"{t:06d}.json")
    expected = set(FORMATS) if j["fmt"] == "mix" else {j["fmt"]}
    values = {f: v["J"] for f, v in obj["fresh"].items()}
    if (
        obj["step"] != t
        or set(values) != expected
        or not all(0 <= x <= 1 for x in values.values())
    ):
        raise ValueError("Invalid V trajectory frame")
    return values


def _block(folder, jobs, register):
    mix = {(j["pe"], j["depth"]): j for j in jobs if j["fmt"] == "mix"}
    single = {j["fmt"]: j for j in jobs if j["fmt"] != "mix"}
    if (
        len(jobs) != 16
        or set(mix) != {(p, d) for p in RULE for d in DEPTHS}
        or set(single) != set(FORMATS)
    ):
        raise ValueError("Incomplete V trajectory block")
    points = {}
    for t in range(100000, 128001, 4000):
        points[t] = _effects({k: _fresh(folder, j, t) for k, j in mix.items()}, register)
    contrasts = {
        k: _drift(
            mean(v[k] for t, v in points.items() if t <= 112000),
            mean(v[k] for t, v in points.items() if t > 112000),
        )
        for k in points[128000]
    }
    curves = {f: {t: _fresh(folder, j, t)[f] for t in frames()} for f, j in single.items()}
    b = {}
    for end in (32000, 64000, 128000):
        area = {f: learning({t: v[t] for t in frames(end)}, end)["auc"] for f, v in curves.items()}
        b[str(end)] = dict(
            auc=area,
            J={f: v[end] for f, v in curves.items()},
            R03=score(register, area, "RoPE")[0],
        )
    b["gap_change"] = _drift(b["32000"]["R03"]["gap"], b["64000"]["R03"]["gap"])
    b["gap_change_64k_to_128k"] = _drift(b["64000"]["R03"]["gap"], b["128000"]["R03"]["gap"])
    return dict(mixed=contrasts, single=b)


def trajectory(folder, rows):
    """Read only V fresh J for complete blocks. Positive P5 means RoPE minus NoPE."""
    register = rules()
    blocks = {}
    for j, _ in rows:
        if j["phase"] != "V":
            raise ValueError("Development V jobs only")
        blocks.setdefault(str(j["block"]), []).append(j)
    if not blocks:
        raise ValueError("No development V jobs")
    results = {b: _block(Path(folder), jobs, register) for b, jobs in blocks.items()}

    def avg(k, w):
        return mean(r["mixed"][k][w] for r in results.values())

    average = {
        k: _drift(avg(k, "early"), avg(k, "late")) for k in next(iter(results.values()))["mixed"]
    }
    return dict(panel="fresh", descriptive_only=True, blocks=results, mean_mixed=average)
