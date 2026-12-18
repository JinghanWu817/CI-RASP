"""CPU-only scoring primitives. Never read model weights or test banks."""

from itertools import combinations
from math import comb, isfinite
from statistics import mean

FORMATS = ("N", "NH", "H", "JI", "MD", "A", "JC", "JF")
BASELINES = ("indent", "named_first", "length", "distance")


def validate_rules(rows):
    ordered = list(combinations(FORMATS, 2))
    if [(r["left"], r["right"]) for r in rows] != ordered:
        raise ValueError("Require the 28 unordered pairs in canonical order")
    for i, (r, (a, b)) in enumerate(zip(rows, ordered), 1):
        if r["id"] != f"Q{i:02d}":
            raise ValueError("Inconsistent comparison ID")
        c = (
            a
            if (a in FORMATS[:2] and b not in FORMATS[:2]) or a in ("H", "JI") and b in FORMATS[4:]
            else "-"
        )
        n = b if a == "MD" else c
        legacy = (
            a
            if (a in FORMATS[:2] and b not in FORMATS[:2])
            or a in FORMATS[2:5]
            and b in FORMATS[5:]
            else "-"
        )
        if (r["common"], r["RoPE"], r["NoPE"], r["v2"], r["named_first"]) != (
            c,
            c,
            n,
            legacy,
            legacy,
        ):
            raise ValueError("Unexpected direction for " + r["id"])
        if any(r[k] not in (a, b, "-") for k in BASELINES):
            raise ValueError("Invalid baseline")


def score(rows, y, rule, lower_better=False):
    """One complete vector, one aggregation level. Caller must block seeds and trees."""
    validate_rules(rows)
    if (
        rule not in ("RoPE", "NoPE", "common", "v2")
        or set(y) != set(FORMATS)
        or not all(map(isfinite, y.values()))
    ):
        raise ValueError("Invalid vector or rule")
    y = {k: (-v if lower_better else v) for k, v in y.items()}

    def utility(r, k):
        return y[r[k]] if r[k] != "-" else (y[r["left"]] + y[r["right"]]) / 2

    margins = {}
    for r in rows:
        if r[rule] != "-":
            sign = 1 if r["left"] == r[rule] else -1
            margins[r["id"]] = sign * (y[r["left"]] - y[r["right"]])
    # Numerical guard against round-off only. No statistical or practical tolerance.
    res = dict(
        hits=sum(v > 1e-9 for v in margins.values()),
        pairs=len(margins),
        ties=sum(abs(v) <= 1e-9 for v in margins.values()),
        gap=mean(margins.values()),
        min_gap=min(margins.values()),
    )
    for k in BASELINES:
        res["gain_vs_" + k] = mean(utility(r, rule) - utility(r, k) for r in rows)
    return res, margins


def frames(limit=128000):
    if limit < 2000 or limit % 2000:
        raise ValueError("Use multiples of 2000")
    return [0, 250, 500, 1000] + list(range(2000, limit + 1, 2000))


def learning(curve, limit=128000, threshold=0.5):
    """Inputs are proportions. Restricted time includes a separate censoring flag."""
    grid = frames(limit)
    if set(curve) != set(grid) or not all(0 <= v <= 1 for v in curve.values()):
        raise ValueError("Incomplete or invalid curve")
    auc = 0.0
    step = None
    for a, b in zip(grid, grid[1:]):
        auc += (curve[a] + curve[b]) * 0.5 * (b - a)
        if step is None and min(curve[a], curve[b]) >= threshold:
            step = b
    return dict(auc=auc / limit, restricted_examples=(step or limit) * 64, censored=step is None)


def gate(records, fmt="mix"):
    """Consecutive full-panel decisions. Thresholds refer to rates before rounding."""
    need = set(FORMATS) if fmt == "mix" else {fmt}
    if not need <= set(FORMATS):
        raise ValueError("Unknown format")
    prior = False
    for t in range(1000, 24001, 1000):
        if t not in records:
            raise ValueError("Missing full gate frame")
        rates = records[t]
        if set(rates) != need or not all(0 <= v <= 1 for v in rates.values()):
            raise ValueError("Incomplete gate")
        good = min(rates.values()) >= 0.95
        if prior and good:
            return t, "PASS"
        prior = good
    return 24000, "BELOW_GATE_24K"


def paired_sign_p(effects):
    vals = list(effects)
    if not vals or not all(map(isfinite, vals)):
        raise ValueError("Missing block")
    wins = sum(v > 1e-9 for v in vals)
    return sum(comb(len(vals), k) for k in range(wins, len(vals) + 1)) / 2 ** len(vals)


def choose_warm(candidates):
    """Paired W blocks. Each wd maps (cell,block) to (step, status, final min rate)."""
    cells = {(l, pe, "mix") for l in (2, 3, 4, 6) for pe in ("rope", "nope")}
    cells.update((4, "rope", s) for s in FORMATS)
    expected = {(c, i) for c in cells for i in range(4)}
    if set(candidates) != {0.1, 0.3}:
        raise ValueError("Need both global settings")
    ranks = {}
    for wd, results in candidates.items():
        if set(results) != expected:
            raise ValueError("Unpaired or incomplete W")
        counts = {c: 0 for c in cells}
        for (c, _), (step, status, rate) in results.items():
            if step not in range(2000, 24001, 1000) or not 0 <= rate <= 1:
                raise ValueError("Bad warm record")
            if status == "PASS" and rate >= 0.95:
                counts[c] += 1
            elif not (status == "BELOW_GATE_24K" and step == 24000):
                raise ValueError("Invalid pass or incomplete training")
        if min(counts.values()) >= 3 and sum(counts.values()) >= 60:
            ranks[wd] = (
                sum(counts.values()),
                min(z[2] for z in results.values()),
                -sum(z[0] for z in results.values()),
                -wd,
            )
    return max(ranks, key=ranks.get) if ranks else None


def stability(series, limit, spacing):
    """Window drift of a single trajectory on a 0..1 scale, point estimates only."""
    if limit not in (64000, 128000) or spacing not in (2000, 4000):
        raise ValueError("Unsupported V grid")

    def window(end):
        vals = [series[t] for t in range(end - 16000 + spacing, end + 1, spacing)]
        if not all(isfinite(v) for v in vals):
            raise ValueError("Missing frame")
        return mean(vals)

    late, early = window(limit), window(limit - 16000)
    return dict(
        early=early, late=late, drift=late - early, within_two_pp=abs(late - early) <= 0.02 + 1e-12
    )


def rules():
    """Load the analytical comparison register included in this distribution."""
    from csv import DictReader
    from importlib.resources import files

    with files("ci_rasp").joinpath("directions.csv").open(encoding="utf-8") as f:
        rows = list(DictReader(f))
    validate_rules(rows)
    return rows
