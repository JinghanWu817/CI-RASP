"""Retrospective deadlines on one observed trajectory. Never generate or rescore text."""

from collections import Counter, defaultdict
from math import fsum

import numpy as np

from .inference import resample
from .models import DEADLINES, OUTPUT_CAP, cap_state


def _receipt(r, b):
    """Return inclusive per-item ranges. At lower deadlines 'pending' is O > b."""
    i = r["I"]
    thinking = r["setting"].endswith("-on")
    if r["missing"]:
        return dict(
            pending=(0, 1),
            valid=(0, 1),
            accuracy=(0, 1),
            O=(0, b),
            U=(i, i + b),
            **({"T": (0, b)} if thinking else {}),
        )
    o = r["O"]
    if not 0 <= o <= OUTPUT_CAP:
        raise ValueError("Output outside the study budget")
    spent = min(b, o)
    pending = int(o > b or r["truncated"])
    valid = int(not pending and not r["invalid"] and r.get("finish", "stop") == "stop")
    y = int(valid and r["correct"] == 1)
    point = dict(pending=pending, valid=valid, accuracy=y, O=spent, U=i + spent)
    ranges = {k: (v, v) for k, v in point.items()}
    if thinking:
        t, start = r["T"], r.get("thought_start")
        if t is None:
            ranges["T"] = (0, spent)
        elif not 0 <= t <= o:
            raise ValueError("Inconsistent thought count")
        elif o <= b or t == 0:
            ranges["T"] = (t, t)
        elif start is None:
            ranges["T"] = (max(0, t - (o - b)), min(t, b))
        else:
            if not 0 <= start <= o - t:
                raise ValueError("Inconsistent channel boundary")
            prefix = min(t, max(0, b - start))
            ranges["T"] = (prefix, prefix)
    return ranges


def _unit(rows, b):
    measures = [_receipt(r, b) for r in rows]
    # A known failure on any question determines the lower and upper J.
    d = {k: tuple(fsum(x[k][j] for x in measures) / 4 for j in (0, 1)) for k in measures[0]}
    d["J"] = tuple(min(x["accuracy"][j] for x in measures) for j in (0, 1))
    d["tree_pending"] = tuple(max(x["pending"][j] for x in measures) for j in (0, 1))
    return d


def _average(units):
    lo_hi = {k: [fsum(z[k][j] for z in units) / len(units) for j in (0, 1)] for k in units[0]}
    return dict(
        bounds={k: v for k, v in lo_hi.items() if v[0] != v[1]},
        **{k: a if a == b else None for k, (a, b) in lo_hi.items()},
    )


def _counts(trees):
    items = [r for tree in trees for r in tree if not r["missing"]]
    states = Counter(cap_state(r) for r in items if r["truncated"])
    return dict(
        trees=len(trees),
        n=4 * len(trees),
        missing=4 * len(trees) - len(items),
        truncated=sum(states.values()),
        **{"truncated_" + k: states[k] for k in ("open", "closed", "unknown", "off")},
        trees_with_cut=sum(any(r["truncated"] and not r["missing"] for r in t) for t in trees),
        other_invalid=sum(not r["truncated"] and r["invalid"] for r in items),
        wrong_valid=sum(
            not r["truncated"] and not r["invalid"] and r["correct"] == 0 for r in items
        ),
    )


def _summary(by_tree, *, seed, draws):
    trees = [by_tree[k] for k in sorted(by_tree)]
    height = defaultdict(list)
    for i, tree in enumerate(trees):
        if (
            len({(r["variant"], r["query"]) for r in tree}) != 4
            or len(tree) != 4
            or len({r["h"] for r in tree}) != 1
        ):
            raise ValueError("Deadlines require one complete four-query block")
        height[tree[0]["h"]].append(i)
    # The height tables and intervals refer only to the physical cap.
    units = [_unit(t, OUTPUT_CAP) for t in trees]
    curve = {
        b: _average(units if b == OUTPUT_CAP else [_unit(t, b) for t in trees]) for b in DEADLINES
    }
    slices = {}
    for h, idx in sorted(height.items()):
        slices[h] = dict(**_counts([trees[i] for i in idx]), **_average([units[i] for i in idx]))
    # Equal probability per observed tree, with fixed height counts (also for NCBI).
    # Using the same seed and block order pairs all formats in a panel.
    keys = [k for k in ("pending", "tree_pending", "J") if curve[OUTPUT_CAP][k] is not None]
    ci = {}
    if keys:
        factors = [len(height) * len(height[t[0]["h"]]) / len(trees) for t in trees]
        data = np.array([[u[k][0] for k in keys] for u in units])
        _, samples = resample(
            data * np.array(factors)[:, None], [t[0]["h"] for t in trees], seed, draws
        )
        for k, v in zip(keys, samples.T, strict=True):
            ci[k] = np.quantile(v, [0.025, 0.975]).clip(0, 1).tolist()
    return dict(
        **_counts(trees),
        curve=curve,
        by_height=slices,
        ci95=ci,
        degenerate=[k for k, (l, u) in ci.items() if abs(l - u) < 1e-12],
    )


def summarize(rows, *, seed, draws):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        panel = r["panel"]
        key = "ncbi/" + r["view"] if panel == "ncbi" else panel
        block = (panel, r["block"])
        groups[r["setting"], key, r["fmt"]][block].append(r)
        if (
            panel in ("natural", "extra")
            and r["setting"].endswith("-on")
            and r["fmt"] in ("A", "H")
        ):
            groups[r["setting"], "H4", r["fmt"]][block].append(r)
    settings = {}
    for (setting, panel, fmt), tree_map in sorted(groups.items()):
        section = settings.setdefault(setting, {}).setdefault(panel, {})
        section[fmt] = _summary(tree_map, seed=seed, draws=draws)
    return dict(
        output_cap=OUTPUT_CAP,
        deadlines=list(DEADLINES),
        settings=settings,
        pending="O > deadline at earlier points, actual length stops at the cap",
        intervals="Pointwise 95% by paired block, height-stratified at cap only. H4 overlaps natural and extra.",
    )


def markdown(summary):
    """Present the A/H comparison without turning retrospective points into hypothesis votes."""
    lines = [
        "",
        "## Budget curves on the same generations",
        "",
        "Earlier deadlines use observed completion times. Pending at the final cap means an "
        "actual length stop. Every output token is charged, including failed answers. "
        "J requires four correct answers by the deadline. Missing entries have bounds in results.json.",
        "",
        "| H4 setting | Format | Deadline | Pending | Valid | Accuracy | J | Mean T | Mean I + O |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, panels in summary["settings"].items():
        for fmt, data in panels.get("H4", {}).items():
            for b, point in data["curve"].items():
                first = [name, fmt, str(b)]
                rest = [
                    "—" if point[k] is None else f"{point[k]:.4f}"
                    for k in ("pending", "valid", "accuracy", "J", "T", "U")
                ]
                lines.append("| " + " | ".join(first + rest) + " |")
    lines += [
        "",
        "### Natural trees at the full budget",
        "",
        "| Setting | Format | Questions | Cut | Open | Closed | Unknown channel | Blocks with cut | Other invalid | Missing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, panels in summary["settings"].items():
        if not name.endswith("-on"):
            continue
        for fmt, d in panels.get("natural", {}).items():
            fields = (
                "n",
                "truncated",
                "truncated_open",
                "truncated_closed",
                "truncated_unknown",
                "trees_with_cut",
                "other_invalid",
                "missing",
            )
            lines.append("| " + " | ".join([name, fmt, *[str(d[k]) for k in fields]]) + " |")
    return lines
