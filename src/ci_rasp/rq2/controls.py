"""Counterfactual metrics on intact eight-query development views."""

from collections import defaultdict
from itertools import combinations
from statistics import mean


def matched_controls(views, preds):
    if len(views) != len(preds):
        raise ValueError("Missing views")
    buckets = defaultdict(list)
    groups = defaultdict(list)
    for v, p in zip(views, preds, strict=True):
        if v.kind not in ("cross", "boundary") or len(p) != 8 or any(x not in (0, 1) for x in p):
            raise ValueError("Expected the intact matched development bank")
        ok = [a == b for a, b in zip(p, v.y, strict=True)]
        buckets["J8"].append(all(ok))
        groups[v.kind, v.group].append(ok)
        for i, j in combinations(range(8), 2):
            if v.y[i] == v.y[j]:
                continue
            if v.s[i] == v.s[j]:
                buckets["change_target_both"].append(ok[i] and ok[j])
            if v.t[i] == v.t[j]:
                buckets["change_source_both"].append(ok[i] and ok[j])
    for (kind, _), xs in groups.items():
        if len(xs) != (2 if kind == "cross" else 4):
            raise ValueError("Incomplete counterfactual group")
        buckets[kind + "_focus"].append(all(x[0] for x in xs))
        buckets[kind + "_whole"].append(all(all(x) for x in xs))
    return {k: dict(n=len(v), rate=mean(v)) for k, v in buckets.items()}


def direction_controls(views, preds):
    """Both orientations must be correct. The alternate training rows are shuffled."""
    outcome = defaultdict(list)
    if not views:
        raise ValueError("Missing directional training rows")
    for v, answers in zip(views, preds, strict=True):
        if v.kind != "direction" or len(answers) != 8 or any(a not in (0, 1) for a in answers):
            raise ValueError("Expected predictions for the directional supplement")
        ok = {(s, t): a == y for s, t, a, y in zip(v.s, v.t, answers, v.y, strict=True)}
        pairs = {(s, t) for s, t in ok if s < t and (t, s) in ok}
        if len(pairs) != 2 or sum(s == 0 for s, t in pairs) != 1:
            raise ValueError("Expected one root and one non-root reversal")
        for s, t in pairs:
            role = "root" if s == 0 else "nonroot"
            outcome[role + "_both"].append(ok[s, t] and ok[t, s])
            outcome[role + "_positive"].append(ok[t, s])
            outcome[role + "_negative"].append(ok[s, t])
    return {k: dict(n=len(v), rate=mean(v)) for k, v in outcome.items()}
