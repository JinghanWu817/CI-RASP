"""Fixed-budget secondary analyses. No result here changes a primary vote.

Each row of a bootstrap matrix is one whole tree. Columns carry either the
two endpoints of a measurement range or all components of a derived effect.
Both endpoints use the same tree multiplicities in every draw.
"""

from __future__ import annotations

from statistics import fmean

import numpy as np

from .inference import interval, resample, score
from .models import DEADLINES, OUTPUT_CAP, cap_state


def cap_range(row, name):
    state = cap_state(row)
    if state == "missing" or (state == "unknown" and name == "C_open"):
        return 0, 1
    event = int(state != "stop" if name == "C" else state == "open")
    return event, event


def _draws(values, heights, seed, draws):
    point, reps = resample(values, heights, seed, draws)
    return np.vstack((point, reps))


def _effect(values):
    """Do not silently condition on positive-denominator replicates."""
    if not np.isfinite(values).all():
        return dict(
            estimate=float(values[0]) if np.isfinite(values[0]) else None,
            valid_draws=int(np.isfinite(values[1:]).sum()),
            status="unresolved",
        )
    result = interval(values[0], values[1:])
    result.pop("p")
    return result


def thinking(units, budget, heights, seed, draws, primary):
    """Extend only possibly open cuts, after taking signed measurement bounds."""
    values = []
    for unit, extra, h in zip(units, budget, heights, strict=True):
        # Equal weight per height in resample. The contrast weights are ±1/2
        # on four heights, hence 5/2 before averaging over five strata.
        if h == 6:
            values.append((0, 0, 0, 0))
            continue
        lo, hi = unit["G_T_min"], unit["G_T_max"]
        if lo is None or hi is None:
            return dict(status="unresolved", by_K={})
        neg, pos = extra["C_open_explicit_max"], extra["C_open_implicit_max"]
        if h <= 5:
            lo, hi, neg, pos = -hi, -lo, pos, neg
        values.append((lo, hi, neg, pos))
    lo, hi, neg, pos = 2.5 * _draws(values, heights, seed, draws).T
    theta = float(lo[0]) if lo[0] == hi[0] else None
    by_k = {}
    for k in DEADLINES:
        worst, best = _effect(lo - k * neg), _effect(hi + k * pos)
        robust = None
        if primary is not None and not worst["degenerate"]:
            robust = primary and worst["lower"] > 1e-12
        by_k[k] = dict(min=worst, max=best, robust=robust)
    return dict(
        main_K=OUTPUT_CAP,
        theta_range=[float(lo[0]), float(hi[0])],
        negative_weight=float(neg[0]),
        positive_weight=float(pos[0]),
        tipping_K=float(theta / neg[0]) if theta is not None and theta > 0 and neg[0] else None,
        no_negative_tail=bool(not neg[0]),
        by_K=by_k,
    )


def _minus(a, b):
    return a[0] - b[1], a[1] - b[0]


def _indicator(event, value):
    """Range of 1{event} * value. Preserve negative contributions."""
    if event[0]:
        return value
    if not event[1]:
        return 0, 0
    return min(value[0], 0), max(value[1], 0)


def _combine(values, operation):
    return tuple(map(operation, zip(*values)))


def _both(a, b):
    return min(a[0], b[0]), min(a[1], b[1])


def _complement(a):
    return 1 - a[1], 1 - a[0]


GROUPS = ("neither", "A_only", "H_only", "both")


def _transitions(a, h, total):
    """The four contributions use the entire denominator, never the cell size."""
    ca, ch = a["C"], h["C"]
    out = {
        "total": total,
        "C_A": ca,
        "C_H": ch,
        "C_A_minus_H": _minus(ca, ch),
        "A_cap_H_correct": _both(ca, h["Y"]),
        "H_cap_A_correct": _both(ch, a["Y"]),
    }
    events = (
        _both(_complement(ca), _complement(ch)),
        _both(ca, _complement(ch)),
        _both(_complement(ca), ch),
        _both(ca, ch),
    )
    for key, event in zip(GROUPS, events, strict=True):
        out[key] = event
        out[key + "_contribution"] = _indicator(event, total)
    return out


def _receipt(row, truth, cost_range):
    y = truth(row)
    lo, hi = cost_range(row, "U")
    valid = (
        not row.get("invalid") and not row.get("truncated") and row.get("finish", "stop") == "stop"
    )
    return dict(
        C=cap_range(row, "C"),
        Y=(0, 1) if y is None else (y, y),
        V=(0, 1) if row.get("missing") else (int(valid), int(valid)),
        U=(np.nan if lo is None else lo, np.nan if hi is None else hi),
    )


def _tree(rows):
    # A single observed failure fixes J=0 even if other questions are missing.
    return dict(
        C=_combine([x["C"] for x in rows], max),
        Y=_combine([x["Y"] for x in rows], min),
    )


def _unit(parts, truth, cost_range):
    """Pair by exact scheduled question, independent of receipt order."""

    def members(fmt):
        return {
            (row["variant"], row["query"]): _receipt(row, truth, cost_range) for row in parts[fmt]
        }

    a, h = members("A"), members("H")
    questions = []
    for key, x in a.items():
        y = h[key]
        saved = _minus(x["U"], y["U"])
        q = _transitions(x, y, saved)
        q.update(U_A=x["U"], U_H=y["U"])
        for label, field in (("both_valid", "V"), ("both_correct", "Y")):
            q[label] = _both(x[field], y[field])
            q[label + "_saved"] = _indicator(q[label], saved)
        questions.append(q)
    left, right = _tree(a.values()), _tree(h.values())
    tree = _transitions(left, right, _minus(right["Y"], left["Y"]))
    # Only A's caps become successes. Ordinary wrong answers stay wrong.
    plus = _combine([_combine([x["Y"], x["C"]], max) for x in a.values()], min)
    tree.update(
        J_A=left["Y"], J_H=right["Y"], J_A_plus=plus, H_minus_A_plus=_minus(right["Y"], plus)
    )
    return {
        **{
            ("question", key): _combine([q[key] for q in questions], fmean) for key in questions[0]
        },
        **{("tree", key): value for key, value in tree.items()},
    }


def _bounded(cols):
    """Separate identification ranges from sampling intervals on each endpoint."""
    lo, hi = cols.T
    if np.array_equal(lo, hi):
        return _effect(lo)
    left, right = _effect(lo), _effect(hi)
    return dict(estimate=None, range=[left["estimate"], right["estimate"]], min=left, max=right)


def _ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def _decomposition(level, columns, units):
    per_tree = 4 if level == "question" else 1
    data = {key: v for (scope, key), v in columns.items() if scope == level}

    def counted(key):
        counts = [int(sum(u[level, key][i] * per_tree for u in units)) for i in (0, 1)]
        return dict(count=counts[0], count_max=counts[1], **_bounded(data[key]))

    groups = {
        key: dict(share=counted(key), contribution=_bounded(data[key + "_contribution"]))
        for key in GROUPS
    }
    n = per_tree * len(units)
    result = dict(
        n=n,
        unknown_cap_pairs=n - sum(x["share"]["count"] for x in groups.values()),
        groups=groups,
        total=_bounded(data["total"]),
        C_A_minus_H=_bounded(data["C_A_minus_H"]),
        **{key: counted(key) for key in ("C_A", "C_H", "A_cap_H_correct", "H_cap_A_correct")},
    )
    if level == "question":
        for key in ("both_valid", "both_correct"):
            coverage, saved = data[key], data[key + "_saved"]
            if np.array_equal(coverage[:, 0], coverage[:, 1]):
                conditional = _bounded(_ratio(saved, coverage))
            else:
                conditional = dict(estimate=None, status="unknown_membership")
            result[key] = dict(coverage=counted(key), conditional_saved_total=conditional)
    else:
        result["J_H_ceiling_from_known_caps"] = 1 - float(data["C_H"][0, 0])
    return result


def _quality(key, units, heights, *, paired=False):
    lo, hi = zip(*(u["tree", key] for u in units))
    left = score(lo, heights, paired=paired)
    if lo == hi:
        return left
    right = score(hi, heights, paired=paired)
    return dict(
        estimate=None,
        range=[left["estimate"], right["estimate"]],
        min=left,
        max=right,
        decision_lower=left["decision_lower"],
    )


def paired(roster, primary, seed, draws, *, truth, cost_range):
    """Secondary H4 accounting on all scheduled pairs, including missing receipts."""
    heights = [h for _, h, _ in roster]
    units = [_unit(parts, truth, cost_range) for _, _, parts in roster]
    keys = list(units[0])
    values = np.array([[u[k] for k in keys] for u in units], dtype=float)
    sampled = _draws(values.reshape(len(units), -1), heights, seed, draws)
    columns = dict(zip(keys, sampled.reshape(draws + 1, -1, 2).transpose(1, 0, 2), strict=True))
    decomposition = {
        level: _decomposition(level, columns, units) for level in ("question", "tree")
    }
    improvement = _quality("H_minus_A_plus", units, heights, paired=True)
    ua, uh, ch = (columns["question", k] for k in ("U_A", "U_H", "C_H"))
    point_known = all(x[0, 0] == x[0, 1] for x in (ua, uh, ch))
    tipping = None
    if point_known and ch[0, 0] > 0 and ua[0, 0] > uh[0, 0]:
        tipping = float((ua[0, 0] - uh[0, 0]) / ch[0, 0])
    by_k = {}
    for k in DEADLINES:
        # Take the ratio *within* each paired draw, including the same draw's
        # per-question H cap rate. Reverse A's measurement endpoints.
        ratio = _bounded(_ratio(uh + k * ch, ua[:, ::-1]))
        worst = ratio.get("max", ratio)
        robust = None
        if primary["passed"] is not None and not worst.get("degenerate", True):
            robust = bool(
                primary["passed"] and improvement["decision_lower"] > -0.02 and worst["upper"] < 1
            )
        by_k[k] = dict(U_H_over_A=ratio, robust=robust)
    return dict(
        J_A_score=_quality("J_A", units, heights),
        decomposition=decomposition,
        pro_A=dict(
            main_K=OUTPUT_CAP,
            J_A_plus=_bounded(columns["tree", "J_A_plus"]),
            H_minus_A_plus=improvement,
            tipping_K=tipping,
            already_no_savings=bool(ua[0, 0] <= uh[0, 0]) if point_known else None,
            no_H_tail=bool(not ch[0, 1]),
            by_K=by_k,
        ),
    )
