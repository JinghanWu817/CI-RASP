"""Predeclared W selection and V warm-up checks on 8,000-question panels.

All comparisons use counts. Rates are only for readable reports. Curves use
integer update numbers, and each observation is the number of double hits.
"""

from itertools import product

from ..formats import FORMATS


N = 8000
GATE = 7600  # 95%
HIGH = 7760  # 97%
FLOOR = 7360  # 92%
STEP = 1000
CAP = 24000
WINDOWS = range(3 * STEP, CAP + 1, STEP)
DECAYS = (0.1, 0.3)
W_SEEDS = (100, 101, 102, 103)
V_SEEDS = (200, 201)
MIXED = tuple(product((2, 3, 4, 6), ("rope", "nope"), ("mix",)))
SINGLE = tuple((4, "rope", fmt) for fmt in FORMATS)
PARENT = (4, "rope", "mix")


def _tau(tau):
    if type(tau) is not int or tau not in WINDOWS:
        raise ValueError("Expected a 3k–24k warm-up checkpoint")


def _steps(curve, end):
    if (
        not isinstance(curve, dict)
        or any(type(t) is not int for t in curve)
        or set(curve) != set(range(STEP, end + 1, STEP))
    ):
        raise ValueError("Incomplete or unexpected warm-up checkpoints")
    return sorted(curve)


def _hits(value):
    if type(value) is not int or not 0 <= value <= N:
        raise ValueError("Expected an integer double-hit count in 0..8000")
    return value


def _pair_minima(counts, end):
    return {t: min(counts[t - STEP], counts[t]) for t in range(2 * STEP, end + 1, STEP)}


def fixed(counts, tau):
    """Score the prefix through tau, optionally from a full W trajectory."""
    _tau(tau)
    for t in _steps(counts, CAP if CAP in counts else tau):
        _hits(counts[t])
    pairs = _pair_minima(counts, tau)
    p = pairs[tau]
    peak = max(pairs.values())
    drop = peak - p
    limit = 240 if p >= HIGH else 160
    below = min(counts[tau - 2 * STEP], p) < GATE
    exceeded = drop > limit
    status = "PASS_FIXED"
    if counts[tau] < GATE:
        status = "BELOW_GATE_FIXED"
    elif below or exceeded:
        status = "UNSTABLE_FIXED"
    return dict(
        status=status,
        passed=status == "PASS_FIXED",
        step=tau,
        first_pass=next((t for t, hits in pairs.items() if hits >= GATE), None),
        hits=counts[tau],
        rate=counts[tau] / N,
        p=p / N,
        peak=peak / N,
        drop=drop / N,
        tolerance=limit / N,
        high_exempt=p >= HIGH and drop > 160 and not below,
        below_95=below,
        drop_exceeded=exceeded,
    )


def _panel(curve, formats, end):
    """Validate every active format before reducing to the weakest format."""
    out = {}
    for t in _steps(curve, end):
        if not isinstance(curve[t], dict) or set(curve[t]) != set(formats):
            raise ValueError("Incomplete or unexpected warm-up formats")
        out[t] = min(_hits(v) for v in curve[t].values())
    return out


def _dynamic(dw, full=False):
    """A stops at the first joint pass. W's 4L RoPE extension is diagnostic."""
    if not dw or any(type(t) is not int or t < STEP or t > CAP for t in dw):
        raise ValueError("Invalid dynamic trajectory")
    end = CAP if full else max(dw)
    pairs = _pair_minima(_panel(dw, FORMATS, end), end)
    first = next((t for t, hits in pairs.items() if hits >= GATE), None)
    if not full and end != (first or CAP):
        raise ValueError("Dynamic trajectory must stop at the first pass or 24k")
    return first


def _matrix(rows, seeds, cells, decays):
    expected = set(product(decays, seeds, cells))
    result = {}
    for job, *panels in rows:
        cell = (job["depth"], job["pe"], job["fmt"])
        key = (job["wd"], job["seed"], cell)
        if (
            type(job["depth"]) is not int
            or type(job["seed"]) is not int
            or key not in expected
            or key in result
        ):
            raise ValueError("Duplicate or unassigned warm-up cell")
        result[key] = panels
    if set(result) != expected:
        raise ValueError("Incomplete warm-up matrix")
    return result


def parent_minima(rows, tau):
    """Summarize mixed-parent readiness without changing W/V decisions."""
    _tau(tau)
    rows = list(rows)
    seeds = W_SEEDS if len(rows) == len(W_SEEDS) else V_SEEDS
    if not rows or rows[0][0]["wd"] not in DECAYS:
        raise ValueError("Missing parent trajectories or invalid weight decay")
    wd = rows[0][0]["wd"]
    curves = {}
    for (_, seed, _), (curve,) in _matrix(rows, seeds, (PARENT,), (wd,)).items():
        _panel(curve, FORMATS, CAP)
        curves[seed] = curve[tau]
    lowest = {f: min((curves[s][f], s) for s in seeds) for f in FORMATS}
    return dict(
        minimum={f: hits / N for f, (hits, _) in lowest.items()},
        worst_seed={f: s for f, (_, s) in lowest.items()},
        below_90=[f for f, (hits, _) in lowest.items() if hits < 7200],
    )


def select_w(rows):
    """Choose one weight decay and duration for all single-format learners."""
    rows = list(rows)
    matrix = _matrix(rows, W_SEEDS, MIXED + SINGLE, DECAYS)
    candidates = []
    mixed = []
    for wd in DECAYS:
        a_by_cell = {}
        for cell in MIXED:
            label = f"L{cell[0]}-{cell[1]}"
            a_by_cell[label] = 0
            for seed in W_SEEDS:
                (dw,) = matrix[wd, seed, cell]
                first = _dynamic(dw, full=cell == PARENT)
                a_by_cell[label] += first is not None
                mixed.append(dict(wd=wd, seed=seed, cell=label, first_pass=first))
        a_pass = sum(a_by_cell.values())
        traces = {}
        for cell in SINGLE:
            for seed in W_SEEDS:
                (dw,) = matrix[wd, seed, cell]
                traces[cell[2], seed] = _panel(dw, (cell[2],), CAP)
        for tau in WINDOWS:
            b_by_format = dict.fromkeys(FORMATS, 0)
            details = []
            for (fmt, seed), counts in traces.items():
                result = fixed(counts, tau)
                b_by_format[fmt] += result["passed"]
                details.append(dict(seed=seed, fmt=fmt, **result))
            b_pass = sum(b_by_format.values())
            eligible = (
                min(a_pass, b_pass) >= 30
                and min(a_by_cell.values()) >= 3
                and min(b_by_format.values()) >= 3
            )
            candidates.append(
                dict(
                    wd=wd,
                    tau=tau,
                    eligible=eligible,
                    a_pass=a_pass,
                    b_pass=b_pass,
                    a_by_cell=a_by_cell,
                    b_by_format=b_by_format,
                    details=details,
                )
            )

    best = min(
        (c for c in candidates if c["eligible"]),
        key=lambda c: (-c["b_pass"], c["tau"], -c["a_pass"], c["wd"]),
        default=None,
    )
    result = dict(wd=None, tau=None, candidates=candidates, mixed=mixed, c_parent=None)
    if best is not None:
        parents = [
            (job, dw)
            for job, dw in rows
            if job["wd"] == best["wd"] and (job["depth"], job["pe"], job["fmt"]) == PARENT
        ]
        result.update(wd=best["wd"], tau=best["tau"], c_parent=parent_minima(parents, best["tau"]))
    return result


def accept_v(rows, wd, tau):
    """Validate the locked choice on new seeds and D_V, without reselection."""
    _tau(tau)
    if wd not in DECAYS:
        raise ValueError("Invalid selected weight decay")
    matrix = _matrix(rows, V_SEEDS, MIXED + SINGLE, (wd,))
    details = []
    a_by_cell = {}
    b_by_format = dict.fromkeys(FORMATS, 0)
    lowest = N
    for cell in MIXED:
        label = f"L{cell[0]}-{cell[1]}"
        a_by_cell[label] = 0
        for seed in V_SEEDS:
            dw, dv = matrix[wd, seed, cell]
            first = _dynamic(dw)
            stop = first or CAP
            dev = _panel(dv, FORMATS, stop)
            passed = first is not None and min(dev[stop], dev[stop - STEP]) >= GATE
            a_by_cell[label] += passed
            details.append(
                dict(
                    seed=seed,
                    cell=label,
                    first_pass=first,
                    step=stop,
                    passed=passed,
                    prior_rate=dev[stop - STEP] / N,
                    rate=dev[stop] / N,
                )
            )
    for cell in SINGLE:
        fmt = cell[2]
        for seed in V_SEEDS:
            dw, dv = matrix[wd, seed, cell]
            if dw != {}:
                raise ValueError("Fixed V jobs must supply D_V only")
            row = fixed(_panel(dv, (fmt,), tau), tau)
            b_by_format[fmt] += row["passed"]
            lowest = min(lowest, row["hits"])
            details.append(dict(seed=seed, fmt=fmt, **row))
    counts = dict(
        a_pass=sum(a_by_cell.values()),
        a_cells=sum(v > 0 for v in a_by_cell.values()),
        b_pass=sum(b_by_format.values()),
        b_cells=sum(v > 0 for v in b_by_format.values()),
        b_min=lowest / N,
    )
    checks = dict(
        a_count=counts["a_pass"] >= 15,
        a_coverage=counts["a_cells"] == 8,
        b_count=counts["b_pass"] >= 15,
        b_coverage=counts["b_cells"] == 8,
        b_floor=lowest >= FLOOR,
    )
    return dict(
        approved=all(checks.values()),
        checks=checks,
        counts=counts,
        wd=wd,
        tau=tau,
        a_by_cell=a_by_cell,
        b_by_format=b_by_format,
        details=details,
    )
