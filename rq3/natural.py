"""Secondary natural-tree controls. Selection uses only pre-answer features.

Column zero of a multiplicity matrix is the observed sample. All later
columns are whole-tree replicates shared across all formats and controls.
"""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .inference import _weights, interval


def tree_weights(heights, seed, draws):
    groups = defaultdict(list)
    for i, height in enumerate(heights):
        groups[height].append(i)
    weights = np.ones((len(heights), draws + 1), dtype=np.int32)
    for idx, start, counts in _weights(groups, seed, draws):
        weights[idx, 1 + start : 1 + start + len(counts)] = counts.T
    return weights


def _effect(values):
    """Avoid conditioning the interval on which bootstrap samples had support."""
    valid = np.isfinite(values)
    result = dict(
        estimate=float(values[0]) if valid[0] else None,
        valid_draws=int(valid[1:].sum()),
        status="unresolved",
    )
    if valid.all():
        stats = interval(values[0], values[1:])
        stats.pop("p")  # These controls carry no new directional tests.
        result.update(**stats, status="estimated")
    return result


def _divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def burden(row):
    """Use actual preorder nodes including both endpoints, never token offsets."""
    levels, s, t = (row.get(k) for k in ("levels", "s", "t"))
    if levels is None or s is None or t is None or not 0 <= t < s < len(levels):
        return None
    width = s - t + 1
    endpoint = max(levels[t], levels[s])
    inside = max(levels[t : s + 1]) - endpoint
    if t >= width:
        return inside, max(levels[t - width : t]) - endpoint, "left"
    if s + width < len(levels):
        return inside, max(levels[s + 1 : s + 1 + width]) - endpoint, "right"
    return inside, None, "unavailable"


def _fit(cells, weights, paired):
    """Least squares after demeaning each exact cell anew in each tree draw."""
    labels = ["B_in", "B_out"] if paired else ["B_in"]
    p = len(labels)
    counts = Counter()
    data, limits = [], []
    moments = np.zeros((weights.shape[1], p + 1, p + 1))
    missing = False
    for group in cells.values():
        rows = [q for q in group if not paired or q["burden"][1] is not None]
        if not rows:
            continue
        counts["cells"] += 1
        x = np.array([q["burden"][:p] for q in rows], dtype=float)
        varies = np.ptp(x, axis=0) > 0
        for key, changes in zip(labels, varies):
            counts[key + "_varying_cells"] += int(changes)
        if not varies.any():
            continue
        counts["questions_in_varying_cells"] += len(rows)
        missing |= any(q["gap"][0] is None for q in rows)
        y = np.array([q["gap"][0] for q in rows], dtype=float)
        z = np.column_stack((x, np.nan_to_num(y)))
        w = weights[[q["tree"] for q in rows]].T.astype(float)
        sums = w @ z
        raw = w @ (z[:, :, None] * z[:, None, :]).reshape(len(z), -1)
        moments += raw.reshape(moments.shape) - (
            sums[:, :, None] * sums[:, None, :] / np.maximum(1, w.sum(1))[:, None, None]
        )
        data.extend(x - x.mean(0))
        limits.extend(q["gap"][1:] for q in rows)

    result = dict(support=dict(counts), status="unsupported")
    xx, xy = moments[:, :p, :p], moments[:, :p, p]
    valid = np.linalg.eigvalsh(xx)[:, 0] > 1e-9
    if not valid[0]:
        return result
    beta = np.full_like(xy, np.nan)
    if not missing:
        beta[valid] = np.linalg.solve(xx[valid], xy[valid, :, None])[:, :, 0]
    # For a fixed design each slope is linear in the responses. Use those
    # same coefficients with the request-specific missing-token limits.
    coefficients = np.array(data) @ np.linalg.inv(xx[0])
    if paired:
        labels.append("B_in_minus_out")
        beta = np.column_stack((beta, beta[:, 0] - beta[:, 1]))
        coefficients = np.column_stack((coefficients, coefficients[:, 0] - coefficients[:, 1]))
    for label, values, c in zip(labels, beta.T, coefficients.T):
        result[label] = _effect(values)
        result[label]["range"] = _linear_range(c, limits)
    result["status"] = result["B_in"]["status"]
    return result


def _linear_range(coefficients, ranges):
    z = np.asarray(ranges, dtype=float)
    out = []
    for i in (0, 1):
        chosen = np.where(coefficients > 0, z[:, i], z[:, 1 - i])
        used = coefficients != 0
        value = coefficients[used] @ chosen[used]
        out.append(float(value) if np.isfinite(value) else None)
    return out


def same_height(questions, weights):
    result = {}
    for truth, label in (("Yes", "positive"), ("No", "negative")):
        rows = [q for q in questions if q["answer"] == truth]
        cells = defaultdict(list)
        sides, coverage = Counter(), defaultdict(Counter)
        for q in rows:
            # Holding both depths fixes the hop count only for a positive.
            key = (q["h"], q.get("src_depth"), q.get("dst_depth"))
            if truth == "No":
                key += (q.get("lca"),)
            b = burden(q)
            if b is None or None in key:
                continue
            cells[key].append(dict(q, burden=b))
            sides[b[2]] += 1
            coverage[q["h"]][b[2]] += 1
        eligible = [q for cell in cells.values() for q in cell]
        result[label] = dict(
            questions=len(rows),
            eligible=len(eligible),
            trees=len({q["tree"] for q in eligible}),
            windows=dict(sides),
            window_trees=len({q["tree"] for q in eligible if q["burden"][1] is not None}),
            by_height={h: dict(v) for h, v in coverage.items()},
            all_intervals=_fit(cells, weights, False),
            paired_windows=_fit(cells, weights, True),
        )
    return result


# The reported saving for f-g always means fewer tokens when choosing f.
GRAMMAR_PAIRS = (
    ("H", "A"),
    ("NH", "N"),
    ("N", "A"),
    ("N", "H"),
    ("NH", "A"),
    ("NH", "H"),
    ("JI", "JF"),
    ("JI", "JC"),
    ("JF", "JC"),
)


def common_support(questions, weights, formats):
    rows = [q for q in questions if q["h"] in (4, 5, 7, 8)]
    groups = defaultdict(lambda: [[], []])
    for row in rows:
        key = row.get("src_depth"), row.get("dst_depth"), row["answer"]
        if None not in key and row.get("span") is not None:
            groups[key][int(row["h"] >= 7)].append(row)
    before = [[q for q in rows if (q["h"] >= 7) == high] for high in (False, True)]
    result = _range_overlap(groups, weights, formats)
    result["coverage"]["before"] = _coverage(before, formats)
    result["matched"] = {f"{f}-{g}": _matched(groups, weights, (f, g)) for f, g in GRAMMAR_PAIRS}
    return result


def _coords(q, formats):
    return [q.get("span"), *(q["distance"][f] for f in formats)]


def _coverage(sides, formats):
    labels = ["src_depth", "dst_depth", "span", *("distance_" + f for f in formats)]
    table = {}
    stats = []
    for side, group in zip(("low", "high"), sides):
        data = np.array(
            [[q.get("src_depth"), q.get("dst_depth"), *_coords(q, formats)] for q in group],
            dtype=float,
        ).reshape((-1, len(labels)))
        summary = {}
        for label, x in zip(labels, data.T):
            observed = x[np.isfinite(x)]
            if not len(observed):
                continue
            lo, q1, median, q3, hi = np.quantile(observed, [0, 0.25, 0.5, 0.75, 1])
            summary[label] = dict(
                n=len(observed),
                mean=float(observed.mean()),
                sd=float(observed.std()),
                min=float(lo),
                q25=float(q1),
                median=float(median),
                q75=float(q3),
                max=float(hi),
            )
        table[side] = dict(
            questions=len(group),
            trees=len({q["tree"] for q in group}),
            by_height=dict(Counter(q["h"] for q in group)),
            features=summary,
        )
        stats.append(summary)
    table["balance"] = {}
    for key in labels:
        if not all(key in x for x in stats):
            continue
        a, b = (s[key] for s in stats)
        diff = b["mean"] - a["mean"]
        sd = ((a["sd"] ** 2 + b["sd"] ** 2) / 2) ** 0.5
        table["balance"][key] = dict(
            mean_difference=diff,
            standardized_difference=diff / sd if sd else (None if diff else 0),
            min_difference=b["min"] - a["min"],
            max_difference=b["max"] - a["max"],
        )
    return table


def _ranges(sides, weights, formats):
    """Recompute coordinate-wise intersections from each resampled roster."""
    coords = [np.array([_coords(q, formats) for q in side]) for side in sides]
    w = [weights[[q["tree"] for q in side]] for side in sides]
    present = [a > 0 for a in w]
    keep = [x.copy() for x in present]
    for feature in range(len(formats) + 1):
        for side in (0, 1):
            # Filter by the original (pre-filter) extrema of the opposite side.
            # If that side is empty in a draw it contributes no cell either way.
            x, other = coords[side][:, feature], coords[1 - side][:, feature]
            idx = np.argsort(other)
            active = present[1 - side][idx]
            lower = other[idx[active.argmax(0)]]
            upper = other[idx[::-1][active[::-1].argmax(0)]]
            keep[side] &= (x[:, None] >= lower) & (x[:, None] <= upper)
    return [counts * mask for counts, mask in zip(w, keep)]


def _weighted_sum(w, y):
    x = np.asarray(y, dtype=float)
    good = np.isfinite(x)
    result = np.einsum("i,ij->j", np.nan_to_num(x), w)
    result[(w[~good] > 0).any(0)] = np.nan
    return result


def _range_overlap(groups, weights, formats):
    kept, absent, coverage = [], [], [[], []]
    total = np.zeros(weights.shape[1])
    n = np.zeros_like(total)
    for key, raw in sorted(groups.items()):
        sides = [[q for q in side if None not in _coords(q, formats)] for side in raw]
        if not all(sides):
            absent.append(key)
            continue
        w = _ranges(sides, weights, formats)
        selected = [[q for q, count in zip(side, x[:, 0]) if count] for side, x in zip(sides, w)]
        if not all(selected):
            # Deleting observations can only shrink the coordinate intersection.
            absent.append(key)
            continue
        means = []
        for i, (side, counts) in enumerate(zip(sides, w)):
            coverage[i].extend(selected[i])
            means.append(
                _divide(_weighted_sum(counts, [q["gap"][0] for q in side]), counts.sum(0))
            )
        valid = (w[0].sum(0) > 0) & (w[1].sum(0) > 0)
        delta = means[1] - means[0]
        total[valid] += delta[valid]
        n += valid
        coef = np.concatenate(
            [np.full(len(s), sign / len(s)) for sign, s in zip((-1, 1), selected)]
        )
        kept.append(
            dict(
                cell=key,
                questions=[len(s) for s in selected],
                trees=[len({q["tree"] for q in s}) for s in selected],
                delta=float(delta[0]) if np.isfinite(delta[0]) else None,
                delta_range=_linear_range(coef, [q["gap"][1:] for side in selected for q in side]),
            )
        )
    effect = _effect(_divide(total, n))
    if not kept:
        effect["status"] = "unsupported"
    limits = [None, None]
    if kept:
        bounds = np.array([row["delta_range"] for row in kept], dtype=float).mean(0)
        limits = [float(v) if np.isfinite(v) else None for v in bounds]
    return dict(
        overlap=kept,
        absent=absent,
        equal_cell_delta=effect["estimate"],
        equal_cell_delta_range=limits,
        effect=effect,
        coverage={"after": _coverage(coverage, formats)},
    )


def _costs(left, right):
    # The denominator for a percentage gap is the larger actual token span.
    a, b = np.asarray(left)[:, None, :], np.asarray(right)[None, :, :]
    limits = np.maximum(2, np.maximum(a, b) / 20)
    limits[:, :, 0] = 3
    delta = np.abs(a - b)
    return np.where((delta <= limits).all(axis=2), (delta / limits).sum(axis=2), np.inf)


def _components(cost):
    """Every independent component has its own cardinality and distance optimum."""
    low, high = np.where(np.isfinite(cost))
    n, m = cost.shape
    graph = coo_matrix((np.ones(len(low)), (low, high + n)), shape=(n + m, n + m))
    _, membership = connected_components(graph, directed=False)
    for label in np.unique(membership[low]):
        yield np.flatnonzero(membership[:n] == label), np.flatnonzero(membership[n:] == label)


def _rematch(cost, left, right):
    """Optimal matches for every replicate, treating resampled copies as distinct."""
    n, m = cost.shape
    # A single vertex on either side (or all equal costs) permits direct
    # vectorized allocation in increasing distance, then stable input order.
    if min(n, m) == 1 or np.all(cost == cost[0, 0]):
        count = np.minimum(left.sum(0), right.sum(0))

        def allocation(w, priority):
            order = np.argsort(priority, kind="stable")
            used = np.empty_like(w)
            used[order] = np.diff(np.minimum(w[order].cumsum(0), count), axis=0, prepend=0)
            return used, order[: count[0]]

        a, i = allocation(left, cost[:, 0])
        b, j = allocation(right, cost[0])
        return a, b, (i, j)

    # Collapse repeated small-component multiplicity vectors. Larger
    # components almost always have distinct rosters and need no cache.
    roster = np.vstack([left, right])
    if n + m <= 8 and roster.shape[1] > 128:
        roster, inverse = np.unique(roster, axis=1, return_inverse=True)
        inverse = inverse.ravel()
    else:
        inverse = np.arange(roster.shape[1])
    used = np.zeros_like(roster)
    point = None
    ids = np.arange(n + m)
    for draw, w in enumerate(roster.T):
        li = np.repeat(ids[:n], w[:n])
        ri = np.repeat(ids[:m], w[n:])
        if not len(li) or not len(ri):
            continue
        grid = cost[li[:, None], ri]
        # Each feasible edge costs at most three. One infeasible edge
        # costs more than any feasible matching, enforcing cardinality first.
        ok = np.isfinite(grid)
        grid[~ok] = 3 * min(grid.shape) + 1
        i, j = linear_sum_assignment(grid)
        valid = ok[i, j]
        a, b = li[i[valid]], ri[j[valid]]
        used[:n, draw] = np.bincount(a, minlength=n)
        used[n:, draw] = np.bincount(b, minlength=m)
        if draw == inverse[0]:
            point = a, b
    return used[:n, inverse], used[n:, inverse], point


def _matched(groups, weights, pair):
    f, g = pair
    count = np.zeros(weights.shape[1], dtype=int)
    total, gap_total = np.zeros_like(count, dtype=float), np.zeros_like(count, dtype=float)
    selected = [[], []]
    bounds = []
    for raw in groups.values():
        sides = [[q for q in side if None not in _coords(q, pair)] for side in raw]
        if not all(sides):
            continue
        cost = _costs(*[[_coords(q, pair) for q in side] for side in sides])
        for a, b in _components(cost):
            parts = [[side[i] for i in idx] for side, idx in zip(sides, (a, b))]
            w = [weights[[q["tree"] for q in side]] for side in parts]
            low, high, point = _rematch(cost[np.ix_(a, b)], *w)
            count += low.sum(0)
            for k, (side, counts, idx) in enumerate(zip(parts, (low, high), point)):
                sign = 2 * k - 1
                gap_total += sign * _weighted_sum(counts, [q["gap"][0] for q in side])
                for key, factor in ((g, sign), (f, -sign)):
                    total += factor * _weighted_sum(counts, [q["T"][key][0] for q in side])
                    bounds.extend((factor, side[i]["T"][key][1:]) for i in idx)
                selected[k].extend(side[i] for i in idx)

    effect = _effect(_divide(total, count))
    gap = _effect(_divide(gap_total, count))
    limits, max_diff = [None, None], {}
    if count[0]:
        coef, ranges = zip(*bounds)
        limits = _linear_range(np.asarray(coef) / count[0], ranges)
        a, b = [np.array([_coords(q, pair) for q in side]) for side in selected]
        max_diff = dict(zip(("span", f, g), np.abs(a - b).max(0).tolist()))
    else:
        effect["status"] = gap["status"] = "unsupported"
    return dict(
        n=int(count[0]),
        trees=[len({q["tree"] for q in s}) for s in selected],
        coverage=_coverage(selected, pair),
        max_abs_difference=max_diff,
        high_minus_low_savings=effect,
        savings_range=limits,
        high_minus_low_G_T=gap,
        supported_draws=int(np.count_nonzero(count[1:])),
    )
