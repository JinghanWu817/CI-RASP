"""Natural-tree H1, H2-N, H4 and paired diagnostics. Inputs are joined item, audit and receipt rows.

A missing request should have a placeholder row with missing=True. Entirely
absent cells are detected against the panel design. No available-case result
can replace a missing component of a primary test.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from statistics import fmean

import numpy as np

from . import tail
from .inference import integer_bootstrap, interval, resample, score
from .natural import common_support, same_height, tree_weights

FORMATS = ("N", "NH", "H", "JI", "MD", "A", "JC", "JF")
IMPLICIT = FORMATS[-3:]
EXPLICIT = FORMATS[:5]
DIRECTIONS = (
    list(itertools.product(("N", "NH"), FORMATS[2:]))
    + list(itertools.product(("H", "JI"), IMPLICIT))
    + [("H", "MD"), ("JI", "MD")]
)
UNSCORED = [pair for pair in itertools.combinations(FORMATS, 2) if pair not in DIRECTIONS]
HEIGHTS = (4, 5, 6, 7, 8)
SUBGROUPS = {
    "B12": DIRECTIONS[:12],
    "B6": DIRECTIONS[12:18],
    "B2": DIRECTIONS[18:],
    "without_named": DIRECTIONS[12:],
}


def _group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        key = row[fields[0]] if len(fields) == 1 else tuple(row[f] for f in fields)
        groups[key].append(row)
    return groups


def _mean(values):
    values = list(values)
    if not values or None in values:
        return None
    return fmean(values)


def _difference(a, b):
    return None if a is None or b is None else a - b


def _truth(row):
    if row.get("missing"):
        return None
    if row.get("truncated") or row.get("invalid"):
        return 0
    return row.get("correct")


def _joint(rows):
    values = [_truth(z) for z in rows]
    return None if None in values or not rows else int(all(values))


def _profile(values):
    values = list(values)
    observed = [v for v in values if v is not None]
    if not observed:
        return dict(n=0, missing=len(values))
    q = np.quantile(observed, [0.5, 0.9, 0.95, 0.99])
    return dict(
        n=len(observed),
        missing=len(values) - len(observed),
        mean=fmean(observed),
        p50=float(q[0]),
        p90=float(q[1]),
        p95=float(q[2]),
        p99=float(q[3]),
        maximum=float(max(observed)),
    )


def _cells(x, y):
    return {
        f"{a}{b}": sum(int(i == a and j == b) for i, j in zip(x, y, strict=True))
        for a in (0, 1)
        for b in (0, 1)
    }


def _stratified(values, strata):
    groups = defaultdict(list)
    for label, value in zip(strata, values, strict=True):
        groups[label].append(value)
    return _mean(_mean(group) for group in groups.values())


def _effects(units, strata, seed, draws, *, weights=None):
    """Share block draws across all complete measures. Never fill missing T."""
    result, complete = {}, {}
    if not units:
        return result
    for key in units[0]:
        values = [u[key] for u in units]
        if None in values:
            result[key] = dict(
                estimate=_stratified(values, strata),
                n=len(values),
                missing=values.count(None),
                tested=False,
            )
        else:
            complete[key] = values
    if complete:
        values = np.array(list(complete.values())).T
        if weights is None:
            estimates, samples = resample(values, strata, seed, draws)
        else:
            # A single height uses its own columns in the common whole-tree draw.
            estimates, samples = values.mean(0), weights @ values / len(values)
        for i, key in enumerate(complete):
            result[key] = dict(n=len(units), **interval(estimates[i], samples[:, i]))
    return result


def _positive(effect):
    return bool(effect and not effect.get("degenerate", True) and effect["lower"] > 1e-12)


def _tree_blocks(rows, formats, *, allow_missing=False):
    """Four exact common questions per tree, or four paired interventions."""
    valid = []
    blocks = _group(rows, "block")
    for name, block in sorted(blocks.items()):
        groups = _group(block, "fmt")
        cells = [{(x["variant"], x["query"]) for x in groups[f]} for f in formats]
        if (
            len({r["h"] for r in block}) == 1
            and set(groups) == set(formats)
            and all(len(groups[f]) == 4 for f in formats)
            and len(cells[0]) == 4
            and all(s == cells[0] for s in cells)
            and (allow_missing or all(_joint(groups[f]) is not None for f in formats))
        ):
            valid.append((name, block[0]["h"], groups))
    return valid, len(blocks) - len(valid)


def _mixture_e(numerators):
    """Equal-weight fixed bets on each tree's integer numerator divided by 16."""
    # power imports the direction register above. Share its grid without an import cycle.
    from .power import LAMBDAS

    return fmean(math.prod(1 + lam * x / 16 for x in numerators) for lam in LAMBDAS)


def _rule_gains(joint, formats, numerator):
    """Appendix F.5. Utility on all 28 pairs, splitting every abstention evenly."""
    # Higher ranks win. The two named closes tie, as do H, JI and MD.
    ranks = {
        "indent": {f: int(f in ("NH", "H", "JI", "MD")) for f in FORMATS},
        "named_first": {f: 2 if f in ("N", "NH") else int(f in EXPLICIT) for f in FORMATS},
        **{
            label: {f: _mean(x.get(key) for x in formats[f]) for f in FORMATS}
            for label, key in (("actual_input", "I"), ("actual_distance", "distance"))
        },
    }
    result = {}
    for name, rank in ranks.items():
        if None in rank.values():
            gain = None
        else:
            sign = -1 if name.startswith("actual_") else 1
            rule = sum(
                (joint[f] - joint[g]) * sign * ((rank[f] > rank[g]) - (rank[f] < rank[g]))
                for f, g in itertools.combinations(FORMATS, 2)
            )
            gain = (numerator - rule) / 56
        result["gain_vs_" + name] = gain
    return result


def _h1(rows, seed, draws, paired=False, *, descriptive=False):
    trees, excluded = _tree_blocks(rows, FORMATS)
    strata = [h for _, h, _ in trees]
    expected = 10 if paired else 50
    complete = not excluded and Counter(strata) == {h: expected for h in HEIGHTS}
    result = dict(
        n=len(trees),
        by_height=dict(Counter(strata)),
        incomplete=excluded,
        complete=complete,
        passed=None,
    )
    if paired:
        result["endpoint_flips"] = _endpoint_flips(rows)
    elif not descriptive:
        result.update(
            status="UNRESOLVED",
            percentile_passed=None,
            sparse_review_required=None,
            mixture_e=None,
            e_passed=None,
            e_threshold=80,
        )
    if not trees:
        return result
    units, numerators, j = [], [], {f: [] for f in FORMATS}
    for _, _, formats in trees:
        joint = {f: _joint(formats[f]) for f in FORMATS}
        for f in FORMATS:
            j[f].append(joint[f])
        ds = [joint[f] - joint[g] for f, g in DIRECTIONS]
        numerators.append(sum(ds))
        units.append(
            dict(
                **(_rule_gains(joint, formats, sum(ds)) if not paired else {}),
                random_gain=sum(ds) / 56,
                xml=(joint["H"] - joint["A"]) - (joint["NH"] - joint["N"]),
                **{f"{f}-{g}": joint[f] - joint[g] for f, g in DIRECTIONS + UNSCORED},
            )
        )
    effects = _effects(units, strata, seed, draws)
    effects["P"] = integer_bootstrap(numerators, strata, len(DIRECTIONS), seed, draws)
    pairs = {}
    counts = Counter(strata)
    common = math.lcm(*counts.values())
    weights = [common // counts[h] for h in strata]
    for f, g in DIRECTIONS + UNSCORED:
        name = f"{f}-{g}"
        cells = _cells(j[f], j[g])
        gain, loss, both = [
            _stratified([int(a == x and b == y) for a, b in zip(j[f], j[g])], strata)
            for x, y in ((1, 0), (0, 1), (1, 1))
        ]
        net = sum(w * (a - b) for w, a, b in zip(weights, j[f], j[g], strict=True))
        pairs[name] = dict(
            **effects.pop(name),
            predicted=(f, g) in DIRECTIONS,
            cells=cells,
            disagreement=gain + loss,
            wrong_to_right=gain,
            right_to_wrong=loss,
            both_correct=both,
            net=net / (common * len(counts)),
        )
    for key, directions in SUBGROUPS.items():
        net = {f"{f}-{g}": pairs[f"{f}-{g}"]["net"] for f, g in directions}
        counts_by_tree = [sum(j[f][i] - j[g][i] for f, g in directions) for i in range(len(trees))]
        effects[key] = dict(
            **integer_bootstrap(counts_by_tree, strata, len(directions), seed, draws),
            directions=len(net),
            hits=sum(d > 0 for d in net.values()),
            ties=sum(d == 0 for d in net.values()),
            reversals=[k for k, d in net.items() if d < 0],
        )
    hits = sum(p["predicted"] and p["net"] > 0 for p in pairs.values())
    discordant = sum(len(set(t)) > 1 for t in zip(*j.values()))
    result.update(
        effects,
        J={f: _stratified(x, strata) for f, x in j.items()},
        hits=hits,
        pairs=pairs,
        discordant_trees=discordant,
        sparse_disagreement=discordant < 10,
    )
    if complete and not paired and not descriptive:
        result["mixture_e"] = _mixture_e(numerators)
        result["e_passed"] = hits >= 11 and result["mixture_e"] >= result["e_threshold"]
        result["sparse_review_required"] = discordant < 10
        if not effects["P"]["degenerate"]:
            result["percentile_passed"] = hits >= 11 and effects["P"]["lower"] > 0
        if discordant < 10:
            result["status"] = "REVIEW"
        elif result["percentile_passed"] is not None:
            result["passed"] = result["percentile_passed"]
            result["status"] = "PASS" if result["passed"] else "FAIL"
    if paired:
        result["operations"] = _operations(trees, strata, seed, draws)
    return result


def _endpoint_flips(rows):
    """Split paired endpoint interventions by anchor truth and observed preorder.

    Descriptive only. Count every scheduled pair, even when another response
    excluded the block from its four-way accuracy score.
    """
    cells = defaultdict(list)
    for (_, fmt), group in _group(rows, "block", "fmt").items():
        anchor = next((x for x in group if x["kind"] == "anchor"), None)
        if anchor is None:
            continue
        truth = "positive_anchor" if anchor["answer"] == "Yes" else "negative_anchor"
        for row in group:
            if row["kind"] not in ("source", "target"):
                continue
            span = row.get("span")
            order = (
                "target_before_source"
                if span and span > 0
                else "target_after_source" if span and span < 0 else "unknown"
            )
            cells[truth, order, fmt].append((anchor, row))
    result = {}
    for (truth, order, fmt), pairs in sorted(cells.items()):
        labels = [r["h"] for _, r in pairs]
        both = [_joint(pair) for pair in pairs]
        result.setdefault(truth, {}).setdefault(order, {})[fmt] = dict(
            n=len(pairs),
            by_height=dict(Counter(labels)),
            by_intervention=dict(Counter(r["kind"] for _, r in pairs)),
            missing=both.count(None),
            both=_stratified(both, labels),
            flip_accuracy=_stratified([_truth(r) for _, r in pairs], labels),
        )
    return result


def _label(row):
    if _truth(row) is None or row.get("invalid") or row.get("truncated"):
        return None
    return row["answer"] if _truth(row) else ("Yes" if row["answer"] == "No" else "No")


def _operations(trees, strata, seed, draws):
    units = []
    for _, _, formats in trees:
        metrics = {}
        for fmt, group in formats.items():
            by_kind = {x["kind"]: x for x in group}
            start = by_kind["anchor"]
            labels = [_label(x) for x in group]
            metrics[fmt + "_constant"] = int(None not in labels and len(set(labels)) == 1)
            for kind in ("source", "target", "tree"):
                other = by_kind[kind]
                a, b = _label(start), _label(other)
                metrics[f"{fmt}_{kind}_both"] = _joint([start, other])
                metrics[f"{fmt}_{kind}_wrong_flip"] = int(
                    a is not None and b is not None and a != b and not _truth(start)
                )
                metrics[f"{fmt}_{kind}_same"] = int(a is not None and a == b)
        units.append(metrics)
    return _effects(units, strata, seed, draws)


def _gap(v):
    return _difference(_mean(v[f] for f in IMPLICIT), _mean(v[f] for f in EXPLICIT))


def _cost_range(row, key):
    """Identification bounds; never impute missing T/O as observed zero."""
    i = row.get("I")
    o = None if row.get("missing") else row.get("O")
    t = None if row.get("missing") else row.get("T")
    high = o if o is not None else row.get("cap")
    low = o if o is not None else (0 if t is None else t)
    if key == "T":
        return (t, t) if t is not None else (0, high)
    if key == "O":
        return low, high
    if key == "U":
        return tuple(i + v if i is not None and v is not None else None for v in (low, high))
    raise ValueError("unsupported bounded cost")


def _mean_cost_bounds(rows, key):
    pairs = [_cost_range(r, key) for r in rows]
    return [_mean(pair[i] for pair in pairs) for i in (0, 1)]


T_CONTRASTS = {
    "xml": {"A": 1, "H": -1, "N": -1, "NH": 1},
    "G_T_without_A": {"JC": 0.5, "JF": 0.5, **{f: -0.2 for f in EXPLICIT}},
    **{
        f"{f}-{g}": {f: 1, g: -1} for f, g in (("JF", "JI"), ("JC", "JI"), ("A", "H"), ("N", "NH"))
    },
}


def _linear(values, coefs):
    if any(values[f] is None for f in coefs):
        return None
    return math.fsum(values[f] * c for f, c in coefs.items())


def _metrics(rows):
    """Tree means after matching four common questions across all eight formats."""
    formats = _group(rows, "fmt")
    u = {}

    def observed(x, key):
        if key != "I" and x.get("missing"):
            return None
        return _truth(x) if key == "correct" else x.get(key)

    for key in (
        "T",
        "I",
        "O",
        "U",
        "amortized_seconds",
        "latency",
        "correct",
        "invalid",
        "truncated",
    ):
        averages = {f: _mean(observed(x, key) for x in formats[f]) for f in FORMATS}
        u["G_" + key] = _gap(averages)
        u[key] = _mean(averages.values())
        if key in ("T", "I"):
            u.update({key + "_" + f: v for f, v in averages.items()})
        if key == "I":
            u["xml_input"] = _difference(
                _difference(averages["A"], averages["H"]),
                _difference(averages["N"], averages["NH"]),
            )
            for f, g in (("H", "A"), ("NH", "N")):
                u[f"extra_input_{f}_{g}"] = _difference(averages[f], averages[g])
        if key == "T":
            for label, coefs in T_CONTRASTS.items():
                u[label] = _linear(averages, coefs)
    joint = {f: _joint(formats[f]) for f in FORMATS}
    u["J"] = _mean(joint.values())
    u["G_error_J"] = _gap({f: _difference(1, j) for f, j in joint.items()})
    # A known wrong answer fixes a tree failure even if a different receipt is missing.
    possible = {f: int(all(_truth(x) != 0 for x in formats[f])) for f in FORMATS}
    lower = {f: int(joint[f] == 1) for f in FORMATS}
    u["J_min"], u["J_max"] = _mean(lower.values()), _mean(possible.values())
    for name, a, b in (("min", possible, lower), ("max", lower, possible)):
        u["G_error_J_" + name] = _gap({f: 1 - (a if f in IMPLICIT else b)[f] for f in FORMATS})
    u["error"] = _difference(1, u["correct"])
    u["G_logT"] = _gap(
        {
            f: _mean(None if observed(x, "T") is None else math.log1p(x["T"]) for x in formats[f])
            for f in FORMATS
        }
    )
    # The implicit terms have positive signs, the other five negative.
    for key in ("T", "O", "U"):
        bounds = {f: _mean_cost_bounds(formats[f], key) for f in FORMATS}
        for i, end in enumerate(("min", "max")):
            u[f"{key}_{end}"] = _mean(b[i] for b in bounds.values())
            u[f"G_{key}_{end}"] = _gap(
                {f: bounds[f][i if f in IMPLICIT else 1 - i] for f in FORMATS}
            )
        if key == "T":
            for label, coefs in T_CONTRASTS.items():
                for i, end in enumerate(("min", "max")):
                    v = {f: bounds[f][i if c > 0 else 1 - i] for f, c in coefs.items()}
                    u[f"{label}_{end}"] = _linear(v, coefs)
    return u


def _budget_metrics(rows):
    """Secondary absolute levels and paired contrasts, including unknown cap states."""
    groups = _group(rows, "fmt")
    result = {}
    for name in ("T", "O", "U", "C", "C_open"):
        if name in ("C", "C_open"):
            bounds = {
                f: tuple(map(fmean, zip(*(tail.cap_range(r, name) for r in group))))
                for f, group in groups.items()
            }
        else:
            bounds = {f: _mean_cost_bounds(group, name) for f, group in groups.items()}
        measures = {}
        for label, formats in (("implicit", IMPLICIT), ("explicit", EXPLICIT)):
            measures[f"{name}_{label}"] = [_mean(bounds[f][i] for f in formats) for i in (0, 1)]
        if name in ("C", "C_open"):
            for key, a, b in (
                (f"G_{name}", measures[f"{name}_implicit"], measures[f"{name}_explicit"]),
                (f"{name}_A-H", bounds["A"], bounds["H"]),
                (f"{name}_N-NH", bounds["N"], bounds["NH"]),
            ):
                measures[key] = [a[0] - b[1], a[1] - b[0]]
        for key, (lo, hi) in measures.items():
            result[key] = lo if lo == hi else None
            result[key + "_min"], result[key + "_max"] = lo, hi
    return result


def _delta(a, b):
    diff = {k: _difference(a[k], b[k]) for k in a.keys() & b.keys()}
    for lo in diff:
        if lo.endswith("_min"):
            hi = lo[:-4] + "_max"
            diff[lo] = _difference(a[lo], b[hi])
            diff[hi] = _difference(a[hi], b[lo])
    return dict(sorted(diff.items()))


def _rates(rows):
    return dict(
        n=len(rows),
        missing=sum(bool(x.get("missing")) for x in rows),
        unknown_T=sum(x.get("T") is None and x["setting"].endswith("-on") for x in rows),
        retried=sum(x.get("attempts", 1) > 1 for x in rows),
        truncated=sum(bool(x.get("truncated")) for x in rows),
        invalid=sum(bool(x.get("invalid")) for x in rows),
        error=_difference(1, _mean(_truth(x) for x in rows)),
    )


def _high_minus_low(units, heights, seed, draws):
    if set(heights) != set(HEIGHTS):
        return {}
    # Keep height 6 in the resample, then cancel its contribution exactly.
    signed = []
    for unit, height in zip(units, heights):
        factor = 2.5 if height >= 7 else -2.5 if height <= 5 else 0
        scaled = {
            k: (0 if not factor else None if v is None else factor * v) for k, v in unit.items()
        }
        if factor < 0:
            for key in unit:
                if key.endswith("_min"):
                    hi = key[:-4] + "_max"
                    scaled[key], scaled[hi] = scaled[hi], scaled[key]
        signed.append(scaled)
    return _effects(signed, heights, seed, draws)


def _question_rows(blocks):
    for tree, block in enumerate(blocks.values()):
        for _, group in sorted(_group(block, "variant", "query").items()):
            by = {r["fmt"]: r for r in group}
            t = {
                f: (None if r.get("missing") else r.get("T"), *_cost_range(r, "T"))
                for f, r in by.items()
            }
            gap = tuple(
                _gap({f: v[i if i == 0 or f in IMPLICIT else 3 - i] for f, v in t.items()})
                for i in range(3)
            )
            yield dict(
                by["A"],
                tree=tree,
                T=t,
                gap=gap,
                distance={f: x.get("distance") for f, x in by.items()},
            )


def _savings(blocks, heights, seed, draws):
    """Average and 20 paired differences, oriented as g minus chosen f."""
    result = {}
    for key in ("T", "O", "U"):
        units = []
        for block in blocks.values():
            parts = _group(block, "fmt")
            v = {
                f: _mean(None if r.get("missing") else r.get(key) for r in group)
                for f, group in parts.items()
            }
            bounds = {f: _mean_cost_bounds(parts[f], key) for f in FORMATS}
            u = {f"{f}-{g}": _difference(v[g], v[f]) for f, g in DIRECTIONS}
            u["average"] = _mean(u.values())
            for i, suffix in enumerate(("min", "max")):
                for f, g in DIRECTIONS:
                    u[f"{f}-{g}_{suffix}"] = _difference(bounds[g][i], bounds[f][1 - i])
                # Use the net coefficient for each format to cancel shared
                # unknowns before taking the extrema of the average.
                positive = ("MD", "A", "JC", "JF")
                u["average_" + suffix] = _difference(
                    _mean(bounds[g][i if g in positive else 1 - i] for _, g in DIRECTIONS),
                    _mean(bounds[f][i if f in positive else 1 - i] for f, _ in DIRECTIONS),
                )
            units.append(u)
        if not units:
            continue
        names = ("average", *(f"{f}-{g}" for f, g in DIRECTIONS))
        effects = _effects([{k: u[k] for k in names} for u in units], heights, seed, draws)
        for name in names:
            # On the balanced grid, sum quarter-token differences before
            # dividing to avoid granting hits for floating-point ties.
            if effects[name]["estimate"] is not None and len(set(Counter(heights).values())) == 1:
                effects[name]["estimate"] = _mean(u[name] for u in units)
            effects[name]["range"] = [
                _stratified([u[name + "_" + end] for u in units], heights)
                for end in ("min", "max")
            ]
        avg = effects.pop("average")
        values = [p["estimate"] for p in effects.values()]
        result[key] = dict(
            **avg,
            hits=sum(v is not None and v > 0 for v in values),
            ties=values.count(0),
            reversals=[
                name
                for name, z in effects.items()
                if z["estimate"] is not None and z["estimate"] < 0
            ],
            unknown_pairs=values.count(None),
            pairs=effects,
        )
    return result


def _natural(rows, seed, draws, off):
    raw = _group(rows, "block")
    blocks = {key: group for key, group in sorted(raw.items()) if _complete_grid(group, 4)}
    h = [v[0]["h"] for v in blocks.values()]
    units = [_metrics(group) for group in blocks.values()]
    # h=6 has zero weight in the high-low contrast but belongs to the required
    # five-height panel. Keep partial measurements in the identification bounds.
    incomplete = len(raw) - len(blocks) + sum(u["G_T"] is None for u in units)
    result = dict(
        by_height=dict(Counter(h)),
        incomplete=incomplete,
        complete=not incomplete and Counter(h) == {x: 50 for x in HEIGHTS} and len(raw) == 250,
    )
    weights = tree_weights(h, seed, draws)
    result["curve"] = {
        x: _effects(
            [u for u, k in zip(units, h) if k == x],
            [x] * h.count(x),
            seed,
            draws,
            weights=weights[np.asarray(h) == x, 1:].T,
        )
        for x in sorted(set(h))
    }
    result["overall"] = _effects(units, h, seed, draws)
    result["high_minus_low"] = _high_minus_low(units, h, seed, draws)
    # Keep the original point estimates and bootstrap columns identical. Use the
    # same whole-tree multiplicities for all secondary outcomes and tail bounds.
    budget = [_budget_metrics(group) for group in blocks.values()]

    def add_secondary(target, effects):
        for value in effects.values():
            value.pop("p", None)
        target.update(effects)

    for x, curve in result["curve"].items():
        same = np.asarray(h) == x
        add_secondary(
            curve,
            _effects(
                [u for u, k in zip(budget, h) if k == x],
                [x] * h.count(x),
                seed,
                draws,
                weights=weights[same, 1:].T,
            ),
        )
    add_secondary(result["overall"], _effects(budget, h, seed, draws))
    add_secondary(result["high_minus_low"], _high_minus_low(budget, h, seed, draws))
    if result["high_minus_low"]:
        result["tail"] = tail.thinking(
            units, budget, h, seed, draws, _primary(result, "high_minus_low")
        )
    result["savings"] = _savings(blocks, h, seed, draws)
    questions = list(_question_rows(blocks))
    result["common_support"] = common_support(questions, weights, FORMATS)
    result["same_height"] = same_height(questions, weights)
    result["negative_queries"] = dict(
        Counter(
            f"lca={x.get('lca')},distance={x.get('dist')}"
            for x in questions
            if x["answer"] == "No"
        )
    )
    controls = _group(off, "block")
    interactions, labels = [], []

    def identity(z):
        return (z["h"], z["variant"], z["query"], z["fmt"], z["src"], z["dst"], z["answer"])

    for (name, group), unit, height in zip(blocks.items(), units, h):
        same = controls.get(name, [])
        if same and {identity(z) for z in group} == {identity(z) for z in same}:
            diff = _delta(unit, _metrics(same))
            interactions.append(
                {
                    k: diff[k]
                    for k in (
                        "G_correct",
                        "J",
                        "G_error_J",
                        "O",
                        "U",
                        "G_O",
                        "G_U",
                        "J_min",
                        "J_max",
                        "G_error_J_min",
                        "G_error_J_max",
                        "G_O_min",
                        "G_O_max",
                        "G_U_min",
                        "G_U_max",
                    )
                }
            )
            labels.append(height)
    result["on_minus_off"] = _effects(interactions, labels, seed, draws)
    result["on_minus_off"]["high_minus_low"] = _high_minus_low(interactions, labels, seed, draws)
    return result


def _complete_grid(rows, n):
    cells = _group(rows, "variant", "query")
    return (
        len({r["h"] for r in rows}) == 1
        and len(cells) == n
        and all(Counter(x["fmt"] for x in group) == Counter(FORMATS) for group in cells.values())
    )


def _ratio(numerator, denominator, strata, seed, draws):
    if not denominator or None in numerator or None in denominator or min(denominator) <= 0:
        return None
    point, reps = resample(list(zip(numerator, denominator, strict=True)), strata, seed, draws)
    ratio = interval(point[0] / point[1], reps[:, 0] / reps[:, 1])
    ratio.pop("p")  # The relevant comparison is to one and in the lower direction.
    return dict(n=len(denominator), **ratio)


def _device(rows, seed, draws):
    batches = _group(rows, "batch")
    paired = []
    for batch, group in sorted(batches.items()):
        parts = _group(group, "fmt")
        sessions = {x.get("session") for x in group}
        if (
            None in sessions
            or len(sessions) != 1
            or any(x.get("missing") or x.get("attempts", 1) != 1 for x in group)
        ):
            continue
        costs = {f: {x.get("device_seconds") for x in parts[f]} for f in "AH"}
        if any(len(parts[f]) != 100 or len(costs[f]) != 1 or None in costs[f] for f in "AH"):
            continue
        if any(
            {(x["block"], x["query"]) for x in parts[f]}
            != {(x["block"], x["query"]) for x in parts["A"]}
            for f in "AH"
        ):
            continue
        paired.append(
            dict(
                A=next(iter(costs["A"])) * 10,
                H=next(iter(costs["H"])) * 10,
                first=group[0].get("first"),
                rows=group,
            )
        )
    a, h = ([x[f] for x in paired] for f in "AH")
    result = dict(
        clean_pairs=len(paired),
        excluded=len(batches) - len(paired),
        complete=len(paired) == 38,
        first=dict(Counter(x["first"] for x in paired)),
        gpu_seconds_per_1000=dict(A=_profile(a), H=_profile(h)),
        H_over_A=_ratio(h, a, [0] * len(a), seed, draws),
    )
    for f in "AH":
        valid = [z for x in paired for z in x["rows"] if z["fmt"] == f]
        result[f] = dict(
            ttft_seconds=_profile(z.get("ttft") for z in valid),
            peak_gb=_profile(z.get("peak_gb") for z in valid),
            ttft_plus_decode_seconds=_profile(
                z.get("latency") if z.get("timing_source") == "ttft_plus_decode" else None
                for z in valid
            ),
            latency_seconds=_profile(
                z.get("latency") if z.get("timing_source") == "engine" else None for z in valid
            ),
            amortized_seconds=_profile(z.get("amortized_seconds") for z in valid),
        )
    return result


def _j_range(rows, weights):
    """Worst-case tree-accuracy contrast under missing individual receipts."""
    bounds, labels = [], []
    for block in _group(rows, "block").values():
        groups = _group(block, "fmt")
        lo, hi = 0.0, 0.0
        for f, w in weights.items():
            observed = [_truth(z) for z in groups[f]]
            low = int(len(observed) == 4 and all(observed))
            high = int(0 not in observed)
            lo += min(w * low, w * high)
            hi += max(w * low, w * high)
        bounds.append((lo, hi))
        labels.append(block[0]["h"])
    return [_stratified(list(xs), labels) for xs in zip(*bounds)]


def _quality_cost_bounds(rows):
    """Bound the ratio of full-sample means on the scheduled paired roster."""
    by_block = _group(rows, "block")
    bounds = {}
    for block in by_block.values():
        parts = _group(block, "fmt")
        if not all(len(parts[f]) == 4 for f in "AH"):
            return {"U_H_over_A_range": [None, None], "bounds_complete": False}
    for f in "AH":
        group = [x for x in rows if x["fmt"] == f]
        labels = [x["h"] for x in group]
        bounds["I_" + f] = [_stratified([x["I"] for x in group], labels)] * 2
        for key in ("T", "O", "U"):
            pairs = [_cost_range(x, key) for x in group]
            bounds[key + "_" + f] = [_stratified([z[i] for z in pairs], labels) for i in (0, 1)]
    for name, a, b in (
        ("extra_input", "I_H", "I_A"),
        ("saved_thinking", "T_A", "T_H"),
        ("saved_output", "O_A", "O_H"),
        ("saved_total", "U_A", "U_H"),
    ):
        bounds[name] = [_difference(bounds[a][i], bounds[b][1 - i]) for i in (0, 1)]
    ratio = []
    for i in (0, 1):
        h, a = bounds["U_H"][i], bounds["U_A"][1 - i]
        ratio.append(h / a if h is not None and a and a > 0 else None)
    return dict(
        U_H_over_A_range=ratio,
        cost_ranges=bounds,
        bounds_n=len(by_block),
        bounds_complete=None not in ratio and len(by_block) == 1200,
    )


def _h4(rows, seed, draws):
    quality = [x for x in rows if x["fmt"] in ("A", "H")]
    result = _h4_primary(quality, seed, draws)
    roster, malformed = _tree_blocks(quality, "AH", allow_missing=True)
    if roster and not malformed:
        result.update(
            tail.paired(roster, result, seed, draws, truth=_truth, cost_range=_cost_range)
        )
    return result


def _h4_primary(quality, seed, draws):
    extra = [x for x in quality if x["panel"] == "extra"]
    trees, excluded = _tree_blocks(quality, "AH")
    labels = [h for _, h, _ in trees]
    complete = (
        not excluded
        and Counter(labels) == {x: 240 for x in HEIGHTS}
        and Counter(z["h"] for z in extra) == {x: 190 * 8 for x in HEIGHTS}
        and all(len({z["panel"] for z in parts["A"] + parts["H"]}) == 1 for _, _, parts in trees)
    )
    result = dict(
        n=len(trees),
        by_height=dict(Counter(labels)),
        incomplete=excluded,
        complete=complete,
        device=_device(extra, seed, draws),
        passed=None,
    )
    if quality:
        result.update(_quality_cost_bounds(quality))
    if excluded:
        result.update(
            J_H_range=_j_range(quality, {"H": 1}),
            H_minus_A_range=_j_range(quality, {"H": 1, "A": -1}),
        )
    if not trees:
        return result
    a, h = ([_joint(parts[f]) for _, _, parts in trees] for f in "AH")
    quality_h = score(h, labels)
    improvement = score([x - y for x, y in zip(h, a)], labels, paired=True)
    costs, extra_costs, extra_heights = [], [], []
    for _, height, parts in trees:
        metrics = {
            key + "_" + f: _mean(z.get(key) for z in parts[f])
            for f in "AH"
            for key in ("I", "O", "U", "T")
        }
        metrics.update(
            extra_input=_difference(metrics["I_H"], metrics["I_A"]),
            saved_thinking=_difference(metrics["T_A"], metrics["T_H"]),
            saved_output=_difference(metrics["O_A"], metrics["O_H"]),
            saved_total=_difference(metrics["U_A"], metrics["U_H"]),
        )
        costs.append(metrics)
        if parts["A"][0]["panel"] == "extra":
            extra_costs.append(dict(metrics, H_minus_A=_joint(parts["H"]) - _joint(parts["A"])))
            extra_heights.append(height)
    if extra_costs:
        result["extra_high_minus_low"] = _high_minus_low(extra_costs, extra_heights, seed, draws)
    ratio = _ratio([u["U_H"] for u in costs], [u["U_A"] for u in costs], labels, seed, draws)
    estimates = _effects(costs, labels, seed, draws)
    delta, save = (estimates[k]["estimate"] for k in ("extra_input", "saved_output"))
    threshold = (
        delta / save if delta is not None and save is not None and min(delta, save) > 0 else None
    )
    result.update(
        J_H=quality_h,
        J_A=_stratified(a, labels),
        H_minus_A=improvement,
        cells_HA=_cells(h, a),
        U_H_over_A=ratio,
        costs=estimates,
        break_even_output_over_input=threshold,
    )
    result["distributions"] = {}
    for f in "AH":
        formats = [x for x in quality if x["fmt"] == f]
        both = [x for _, _, parts in trees if _joint(parts["A"] + parts["H"]) for x in parts[f]]
        result["distributions"][f] = {
            name: {
                k: _profile(None if z.get("missing") and k != "I" else z.get(k) for z in subset)
                for k in ("I", "T", "O", "U")
            }
            for name, subset in (
                ("all", formats),
                ("correct", [x for x in formats if _truth(x)]),
                ("both_J", both),
            )
        }
    if complete and ratio and not ratio["degenerate"]:
        result["criteria"] = dict(
            quality=quality_h["decision_lower"] >= 0.95,
            noninferiority=improvement["decision_lower"] > -0.02,
            savings=ratio["upper"] < 1,
        )
        result["passed"] = all(result["criteria"].values())
    return result


def _primary(result, key):
    metric = result.get(key, {}).get("G_T")
    if not result["complete"] or not metric or metric.get("degenerate", True):
        return None
    return _positive(metric)


def _and(*results):
    return None if None in results else all(results)


def _analyze(setting, panels, off, seed, draws):
    result = dict(panels={k: _rates(v) for k, v in panels.items()})
    natural = panels.get("natural", [])
    if setting.endswith("-off"):
        h1 = _h1(natural, seed, draws)
        if h1["incomplete"]:
            h1["P_range"] = _j_range(
                natural, dict(N=0.3, NH=0.3, H=0.1, JI=0.1, MD=-0.2, A=-0.2, JC=-0.2, JF=-0.2)
            )
        result["H1"] = h1
        if panels.get("paired"):
            result["paired"] = _h1(panels["paired"], seed, draws, paired=True)
        return result
    heights = _natural(natural, seed, draws, off)
    rewrites = _h1(natural, seed, draws, descriptive=True)
    rewrites.pop("passed")
    result["on_rewrites"] = rewrites
    result["H2-N"] = dict(natural=heights, passed=_primary(heights, "high_minus_low"))
    result["H4"] = _h4(natural + panels.get("extra", []), seed, draws)
    return result


def summarize(rows: list[dict], *, seed=4000, draws=20000) -> dict:
    """Report independently prespecified hypotheses. None means unresolved.

    Positive signs use the predeclared direction. CI endpoints are two-sided
    95%, lower/upper are separate one-sided 98.75% bounds. H1 coverage never
    substitutes a vote for Gemma 26B and the Granite 8B replication.
    """
    if draws < 1:
        raise ValueError("draws must be positive")
    settings = {}
    rows = [r for r in rows if r["panel"] in ("natural", "paired", "extra")]
    for name, group in _group(rows, "setting").items():
        keys = {(x["panel"], x["block"], x["variant"], x["query"], x["fmt"]) for x in group}
        if len(keys) != len(group):
            raise ValueError(f"duplicate item in {name}")
        settings[name] = _group(group, "panel")
    reports = {}
    for name, panels in sorted(settings.items()):
        off = settings.get(name.removesuffix("-on") + "-off", {}).get("natural", [])
        reports[name] = _analyze(name, panels, off, seed, draws)
    h1 = {k: v["H1"] for k, v in reports.items() if "H1" in v and v["H1"]["complete"]}
    directions = {
        f"{f}-{g}": [name for name, v in h1.items() if v["pairs"][f"{f}-{g}"]["net"] > 0]
        for f, g in DIRECTIONS
    }
    coverage = dict(
        planned=8,
        complete=len(h1),
        positive=sum(v["P"]["numerator"] > 0 for v in h1.values()),
        passed=sum(v["passed"] is True for v in h1.values()),
        sparse_review_required=sorted(k for k, v in h1.items() if v["sparse_review_required"]),
        directions=directions,
    )
    replication = {}
    for key in ("H1", "H2-N", "H4"):
        mode = "-off" if key == "H1" else "-on"
        by_family = {
            m: reports.get(m + mode, {}).get(key, {}).get("passed")
            for m in ("gemma26", "granite8", "qwen36")
        }
        replication[key] = dict(
            **by_family,
            both=_and(by_family["gemma26"], by_family["granite8"]),
            all_three=_and(*by_family.values()),
        )
    replication["H1"]["sparse_review_required"] = [
        k
        for k in ("gemma26-off", "granite8-off", "qwen36-off")
        if k in coverage["sparse_review_required"]
    ]
    return dict(
        seed=seed,
        draws=draws,
        alpha=0.0125,
        settings=reports,
        H1_coverage=coverage,
        replication=replication,
    )
