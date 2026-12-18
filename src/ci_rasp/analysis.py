"""Primary paired inference and secondary representation contrasts.

Matrices have axes [independent seed block, tree, format]. Height is a tree
attribute. All representations, depths and conditions share a resample.
"""

import numpy as np

from .formats import FORMATS
from .scoring import rules, score, paired_sign_p, BASELINES


def vector(values):
    return dict(zip(FORMATS, map(float, values), strict=True))


def paired_draws(arrays, heights, seed, draws):
    x = np.concatenate(arrays, axis=-1).astype(np.float64)
    b, n, p = x.shape
    heights = np.asarray(heights)
    if b < 2 or n != len(heights) or not np.isfinite(x).all() or not ((x >= 0) & (x <= 1)).all():
        raise ValueError("Invalid crossed observations")
    rng = np.random.default_rng(seed)
    out = np.empty((draws, p))
    for k in range(0, draws, 128):
        size = min(128, draws - k)
        blocks = rng.multinomial(b, np.full(b, 1 / b), size) / b
        trees = np.zeros((size, n))
        for h in np.unique(heights):
            idx = np.flatnonzero(heights == h)
            trees[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size) / n
        out[k : k + size] = np.einsum("kb,btf,kt->kf", blocks, x, trees, optimize=True)
    return np.split(out, len(arrays), axis=1)


def _contrast(rows, key):
    # Derive the linear map directly from the scoring rule, including abstentions.
    cols = []
    for basis in np.eye(8):
        stats, margins = score(rows, vector(basis), key)
        cols.append([*margins.values(), *(stats["gain_vs_" + base] for base in BASELINES)])
    return [*margins.keys(), *("gain_vs_" + b for b in BASELINES)], np.array(cols)


def primary(arrays, heights, seed, draws=20000, alpha=0.025):
    labels = {"R01": "NoPE", "R02": "RoPE", "R03": "RoPE"}
    rows = rules()
    samples = paired_draws([arrays[k] for k in labels], heights, seed, draws)
    out = {}
    dist = {}
    for (name, rule), sample in zip(labels.items(), samples):
        block = arrays[name].mean(1)
        per_seed = [score(rows, vector(b), rule)[0] for b in block]
        mean = block.mean(0)
        stats, _ = score(rows, vector(mean), rule)
        effects = [r["gap"] for r in per_seed]
        fractions = [r["hits"] / r["pairs"] - 0.5 for r in per_seed]
        names, proj = _contrast(rows, rule)
        estimates = mean @ proj
        boot = sample @ proj
        dist[name] = (names, estimates, boot)
        out[name] = dict(
            rule=rule,
            formats=vector(mean),
            point=stats,
            by_block=per_seed,
            sign_gap=paired_sign_p(effects),
            sign_hits=paired_sign_p(fractions),
        )
    for family, members in [("A", ["R01", "R02"]), ("B", ["R03"])]:
        p = max(out[m][key] for m in members for key in ["sign_gap", "sign_hits"])
        supported = True
        for extra in [False, True]:
            sl = slice(-4, None) if extra else slice(None, -4)
            errors = np.column_stack([dist[m][2][:, sl] - dist[m][1][sl] for m in members])
            critical = float(np.quantile(errors.max(1), 1 - alpha, method="higher"))
            for m in members:
                names, est, boot = dist[m]
                report = {}
                lo, hi = np.quantile(boot[:, sl], [0.025, 0.975], axis=0)
                for i, key in enumerate(names[sl]):
                    val = float(est[sl][i])
                    degenerate = bool(np.ptp(boot[:, sl][:, i]) < 1e-12)
                    lower = None if degenerate else val - critical
                    if not extra and (lower is None or lower <= 0):
                        supported = False
                    report[key] = dict(
                        estimate=val,
                        lo=float(lo[i]),
                        hi=float(hi[i]),
                        simultaneous_lower=lower,
                        degenerate=degenerate,
                    )
                out[m]["baseline_gains" if extra else "directions"] = report
        out[family] = dict(
            intersection_p=p, alpha=alpha, overall=p <= alpha, all_directions=supported
        )
    return out


def _gain(x):
    return x[..., :5].mean(-1) - x[..., 5:].mean(-1)


def _floor(x):
    # All fifteen rewrites, paired within seed, depth, tree and query block.
    hi = x[..., :5, None]
    lo = x[..., None, 5:]
    q = float((hi != lo).mean())
    gap = float((hi - lo).mean())
    return dict(
        n00=int(((hi == 0) & (lo == 0)).sum()),
        n=int(np.broadcast(hi, lo).size),
        q=q,
        r=gap / q if q else None,
        gap=gap,
    )


def secondary(j, correct, heights):
    """Arrays indexed by PE, then [block,depth,tree,(question),format]."""
    by_pe = {}
    levels = np.asarray(heights)
    depths = (2, 3, 4, 6)
    for pe in ("rope", "nope"):
        x = j[pe].astype(float)
        a = correct[pe].astype(float)
        diff = a[..., :5, None] - a[..., None, 5:]
        p2 = dict(
            rescued=float((diff > 0).mean()),
            broken=float((diff < 0).mean()),
            net=float(diff.mean()),
        )
        d = x.mean((0, 2))
        v = vector(d.mean(0))
        old = score(rules(), v, "v2")[0]
        g23 = d[:, 2:5].mean(1) - d[:, 5:].mean(1)
        g = _gain(x)
        p3 = g[:, :, levels >= 7].mean((0, 2)) - g[:, :, levels <= 5].mean((0, 2))
        by_pe[pe] = dict(
            P1=old["gap"],
            P2=p2,
            P3=float(p3.mean()),
            P3_by_depth=dict(zip(map(str, depths), map(float, p3))),
            P4=dict(H_A=v["H"] - v["A"], interaction=(v["H"] - v["A"]) - (v["NH"] - v["N"])),
            P6=dict(
                JI_JC=v["JI"] - v["JC"],
                JI_JF=v["JI"] - v["JF"],
                vs_length=old["gain_vs_length"],
                vs_distance=old["gain_vs_distance"],
            ),
            P9=float(g23[0] - g23[1]),
            G2_minus_G6=float(g[:, 0].mean() - g[:, -1].mean()),
            depth={str(l): dict(J=vector(d[i]), **_floor(x[:, i])) for i, l in enumerate(depths)},
        )
    r, n = by_pe["rope"]["depth"], by_pe["nope"]["depth"]
    by_pe["P5"] = {k: r[k]["gap"] - n[k]["gap"] for k in r}
    change = vector((j["rope"].astype(float) - j["nope"]).mean((0, 1, 2)))
    by_pe["M01"] = {k: change["MD"] - change[k] for k in ("H", "JI", "A", "JC", "JF")}
    return by_pe
