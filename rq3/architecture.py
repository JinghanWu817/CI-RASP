"""Appendix G.8. Conditional comparisons never change the primary directions."""

from collections import Counter, defaultdict
from math import log1p
from statistics import fmean

import numpy as np
from scipy.optimize import linear_sum_assignment

from .inference import bootstrap, holm, interval
from .models import SEED


def match(left, right):
    """Unmatched vertices are free on the right. A dummy column means skip a left item."""
    if not len(left) or not len(right):
        return []
    d = np.abs(np.subtract.outer(left, right))
    cost = 3 * len(left) + 1
    c = np.pad(np.where(d <= 3, d, cost * 2), ((0, 0), (0, len(left))), constant_values=cost)
    i, j = linear_sum_assignment(c)
    return [(int(a), int(b)) for a, b in zip(i, j) if b < len(right)]


def _visible(r, w=4):
    values = (r["k_src"], r["k_dst"])
    if any(k is not None and k > w for k in values):
        return False
    return None if None in values else True


def _bounds(values):
    n = len(values)
    return [values.count(True) / n, (n - values.count(False)) / n]


def input_support(rows):
    """No prediction, label or generated count enters any visibility decision."""
    natural = defaultdict(list)
    windows = defaultdict(Counter)
    for r in rows:
        s = r["setting"]
        if s.startswith(("gemma", "exaone")):
            if r["panel"] == "natural":
                windows[s][f'{r["fmt"]}/{r["vis_src"]}/{r["vis_dst"]}'] += 1
            if r["panel"] == "paired" and r["kind"] == "anchor" and r.get("rho") is not None:
                windows[s]["equal_length"] += 1
                windows[s]["all_changes_outside_cone"] += int(r["within_local_cone"] is False)
        if r["panel"] == "natural" and s.startswith("qwen") and r["fmt"] in ("H", "JI", "MD"):
            natural[s, r["fmt"]].append(r)
    result = {"windows": dict(windows)}
    for (s, f), v in sorted(natural.items()):
        result.setdefault(s, {})[f] = {
            str(w): dict(
                both=_bounds([_visible(r, w) for r in v]),
                **{
                    k: _bounds([None if r["k_" + k] is None else r["k_" + k] <= w for r in v])
                    for k in ("src", "dst")
                },
            )
            for w in range(2, 9)
        }
    for s in {s for s, _ in natural}:
        d = result[s]
        d["condition"] = all(d["MD"]["4"]["both"][0] > d[f]["4"]["both"][1] for f in ("H", "JI"))
    return result


def _paired_groups(by, setting, short=False):
    cells = defaultdict(lambda: [[], []])
    coverage = Counter()
    for (name, b, q), x in sorted(by.items()):
        if name != setting:
            continue
        r = x["JI"]
        if short:
            states = [_visible(x[f]) for f in ("MD", "H", "JI")]
            if None in states:
                coverage["unknown"] += 1
                continue
            visible = states == [True, False, False]
        else:
            visible = r["vis_dst"] == "full"
            if (
                r["vis_src"] != "full"
                or x["JF"]["vis_src"] != "full"
                or x["JF"]["vis_dst"] != "full"
                or r["vis_dst"] not in ("full", "none")
            ):
                coverage["excluded"] += 1
                continue
        key = (r["h"], r["dst_depth"], r["src_depth"], r["answer"])
        cells[key][int(not visible)].append((b, q, r["span"], r["distance"]))
        coverage["exposed" if visible else "control"] += 1
    return [c for c in cells.values() if all(c)], dict(coverage)


def _pairs(groups, weights=None):
    for cell in groups:
        if weights is not None:
            cell = [[item for item in side for _ in range(weights[item[0]])] for side in cell]
        for i, j in match([x[2] for x in cell[0]], [x[2] for x in cell[1]]):
            yield cell[0][i], cell[1][j]


def _group_info(groups, heights):
    pairs = list(_pairs(groups))
    trees = [{p[i][0] for p in pairs} for i in range(2)]
    levels = [sorted({heights[b] for b in bs}) for bs in trees]
    enough = (
        len(pairs) >= 40
        and all(len(bs) >= 30 for bs in trees)
        and all(len(h) >= 3 for h in levels)
    )
    return dict(
        n=len(pairs),
        trees=list(map(len, trees)),
        heights=levels,
        pairs_by_height=dict(Counter(heights[a[0]] for a, _ in pairs)),
        supported=enough,
        token_distance_gaps=[a[3] - b[3] for a, b in pairs],
    )


def _height_mean(pairs, heights, support, contrast):
    """First average matched pairs within height, then the fixed supported heights."""
    cells = defaultdict(list)
    for a, b in pairs:
        cells[heights[a[0]]].append(contrast(a, b))
    if cells.keys() != support:
        return None
    return fmean(fmean(cells[h]) for h in sorted(support))


def _heterogeneity(by, heights, short, seed, draws, static=False):
    configs = (
        [("qwen36-off", "glm47-off"), ("qwen38-off", "granite30-off")]
        if short
        else [("gemma26-off", "glm47-off"), ("gemma31-off", "granite30-off")]
    )
    diagnostics = {}
    designs = []
    for s, ref in configs:
        groups, cov = _paired_groups(by, s, short)
        info = _group_info(groups, heights)
        diagnostics[s] = dict(info, coverage=cov, reference=ref)
        if static or not info["supported"]:
            continue
        values = {}
        required = ("MD", "H", "JI") if short else ("JI", "JF")
        if any(
            by[name, b, q][fmt].get("missing") or by[name, b, q][fmt]["correct"] is None
            for group in groups
            for b, q, _, _ in group[0] + group[1]
            for name in (s, ref)
            for fmt in required
        ):
            diagnostics[s]["missing"] = True
            continue
        for group in groups:
            for b, q, _, _ in group[0] + group[1]:

                def contrast(name):
                    x = by[name, b, q]

                    def c(f):
                        return x[f]["correct"]

                    return c("MD") - (c("H") + c("JI")) / 2 if short else c("JI") - c("JF")

                values[b, q] = contrast(s) - contrast(ref)

        def delta(a, b):
            return values[a[:2]] - values[b[:2]]

        pairs = list(_pairs(groups))
        support = set(info["pairs_by_height"])
        diagnostics[s]["estimate"] = _height_mean(pairs, heights, support, delta)
        diagnostics[s]["cell_means"] = {
            name: {
                fmt: [
                    _height_mean(
                        pairs,
                        heights,
                        support,
                        lambda a, b: by[name, *(a, b)[i][:2]][fmt]["correct"],
                    )
                    for i in (0, 1)
                ]
                for fmt in required
            }
            for name in (s, ref)
        }
        designs.append((groups, values, support))
    result = dict(
        groups=diagnostics, tested=False, status="unresolved", weighting="equal_supported_heights"
    )
    if len(designs) != 2:
        if not all(g["supported"] for g in diagnostics.values()):
            result["status"] = "unsupported"
        return result
    point = fmean(d["estimate"] for d in diagnostics.values())
    result["effect"] = dict(estimate=point, p=None)
    # Same resampled trees for both checkpoint pairs. Re-optimize the matching in every draw.
    rng = np.random.default_rng(seed)
    blocks = defaultdict(list)
    for b, h in sorted(heights.items()):
        blocks[h].append(b)
    counts = {}
    for h in sorted(blocks):
        names = blocks[h]
        mult = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)
        counts.update(zip(names, mult.T))
    replicates = []
    for i in range(draws):
        weights = {b: int(c[i]) for b, c in counts.items()}
        diffs = []
        for groups, v, support in designs:
            z = _height_mean(
                _pairs(groups, weights),
                heights,
                support,
                lambda a, b: v[a[:2]] - v[b[:2]],
            )
            if z is not None:
                diffs.append(z)
        if len(diffs) == 2:
            replicates.append(fmean(diffs))
    result["valid_draws"] = len(replicates)
    if draws and len(replicates) == draws:
        result["effect"] = interval(point, replicates)
        if result["effect"]["p"] is not None:
            result.update(tested=True, status="tested")
    else:
        # Conditioning on successful rematches would select bootstrap draws
        # using their composition. Keep the point only, with no test or CI.
        result["reason"] = "unmatched_supported_height_in_resample"
    return result


def _index(rows):
    by = defaultdict(dict)
    heights = {}
    for r in rows:
        if r["panel"] != "natural":
            continue
        key = (r["setting"], r["block"], r["query"])
        by[key][r["fmt"]] = r
        heights[r["block"]] = r["h"]
    return by, heights


def frozen_groups(rows):
    by, heights = _index(rows)
    return {
        label: _heterogeneity(by, heights, flag, 0, 0, True)["groups"]
        for flag, label in [(True, "short"), (False, "window")]
    }


def architecture(rows, *, seed=SEED, draws=20000):
    by, heights = _index(rows)
    support = input_support(rows)
    questions = defaultdict(list)
    for (s, b, q), x in sorted(by.items()):
        questions[s, b].append(x)
    blocks = sorted(heights)
    strata = [heights[b] for b in blocks]

    def estimate(v):
        if not np.all(np.isfinite(v)):
            return dict(estimate=None, p=None, missing=True)
        return bootstrap(v, strata, seed=seed, draws=draws)

    def avg(v):
        return float(v.mean()) if np.isfinite(v).all() else None

    D, M, MT = {}, {}, {}
    profiles = {}
    for s in sorted({key[0] for key in questions}):
        data = [questions[s, b] for b in blocks]
        if s.endswith("-on"):
            if any(
                r.get("missing") or r["T"] is None
                for z in data
                for x in z
                for f, r in x.items()
                if f in ("MD", "H", "JI")
            ):
                continue

            def t(f):
                return np.array([fmean(log1p(x[f]["T"]) for x in z) for z in data])

            MT[s] = t("MD") - (t("H") + t("JI")) / 2
            continue

        def j(f):
            return np.array(
                [
                    (
                        np.nan
                        if any(x[f].get("missing") or x[f]["correct"] is None for x in z)
                        else float(all(x[f]["correct"] for x in z))
                    )
                    for z in data
                ]
            )

        D[s] = j("N") - j("H")
        M[s] = j("MD") - (j("H") + j("JI")) / 2
        profiles[s] = dict(
            D=avg(D[s]),
            M=avg(M[s]),
            n=avg(j("N")),
            h=avg(j("H")),
            disagree=avg(abs(D[s])),
            n_win=(
                float(np.mean(D[s][D[s] != 0] > 0))
                if np.isfinite(D[s]).all() and np.any(D[s] != 0)
                else None
            ),
            xml=estimate((j("H") - j("A")) - (j("NH") - j("N"))),
            pairs={
                a + "-" + b: avg(j(a) - j(b))
                for a, b in [
                    ("N", "A"),
                    ("NH", "H"),
                    ("H", "A"),
                    ("NH", "N"),
                    ("H", "MD"),
                    ("JI", "MD"),
                    ("A", "MD"),
                    ("JC", "MD"),
                    ("JF", "MD"),
                ]
            },
        )
    pa = {}
    for key, a, b in [
        ("granite", "granite8-off", "granite30-off"),
        ("gemma", "gemma26-off", "gemma31-off"),
    ]:
        pa[key] = dict(
            estimate(D[a] - D[b]),
            reversal=(
                bool(D[a].mean() > 0 > D[b].mean()) if np.isfinite(D[a] - D[b]).all() else None
            ),
        )
    adjusted = holm({k: v["p"] for k, v in pa.items()})
    pa["qwen_descriptive"] = estimate(D["qwen36-off"] - D["qwen38-off"])
    q1 = M["qwen38-off"] - M["granite30-off"]
    q2 = M["qwen36-off"] - M["glm47-off"]

    def conditioned(v, supported, lower=False):
        out = estimate(v)
        if not supported:
            out.update(p=None, status="unsupported")
        else:
            if lower:
                out["p"] = estimate(-v)["p"]
            out["status"] = "unresolved" if out["p"] is None else "tested"
        return out

    cond = all(support[x]["condition"] for x in ("qwen36-off", "qwen38-off"))
    cq = conditioned((q1 + q2) / 2, cond)
    cost_cond = support.get("qwen36-on", {}).get("condition")
    pb = dict(
        CQ=cq,
        status=cq["status"],
        components=[conditioned(v, cond) for v in (q1, q2)],
        condition=cond,
        matched=_heterogeneity(by, heights, True, seed, draws),
        cost=None,
        cost_condition=cost_cond,
        cost_status="unsupported" if cost_cond is False else "unresolved",
    )
    p = {"CQ": cq["p"], "cost": None, "P-C": None}
    if all(k in MT for k in ("qwen36-on", "gemma26-on", "granite8-on")):
        comps = [MT["qwen36-on"] - MT[x] for x in ("gemma26-on", "granite8-on")]
        diff = (comps[0] + comps[1]) / 2
        cost = conditioned(diff, cost_cond, lower=True)
        pb.update(
            cost=cost,
            cost_status=cost["status"],
            cost_components=[conditioned(v, cost_cond) for v in comps],
        )
        p["cost"] = cost["p"]
    pc = _heterogeneity(by, heights, False, seed, draws)
    if pc["tested"]:
        p["P-C"] = pc["effect"]["p"]
    return {
        "P-A": pa,
        "family_holm": adjusted,
        "P-B": pb,
        "P-C": pc,
        "conditional_holm": holm(p),
        "support": support,
        "profiles": profiles,
    }
