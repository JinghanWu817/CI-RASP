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
        per_seed = [
            dict(score(rows, vector(b), rule)[0], block=i, formats=vector(b))
            for i, b in enumerate(block)
        ]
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
            blocks=len(per_seed),
            wins_gap=sum(v > 1e-9 for v in effects),
            wins_hits=sum(v > 1e-9 for v in fractions),
            gap_interval=list(
                map(float, np.quantile(boot[:, : -len(BASELINES)].mean(1), [0.025, 0.975]))
            ),
            sign_gap=paired_sign_p(effects),
            sign_hits=paired_sign_p(fractions),
        )
    for family, members in [("A", ["R01", "R02"]), ("B", ["R03"])]:
        p = max(out[m][key] for m in members for key in ["sign_gap", "sign_hits"])
        supported = True
        for extra in [False, True]:
            sl = slice(-len(BASELINES), None) if extra else slice(None, -len(BASELINES))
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
        common_failure=float(((hi == 0) & (lo == 0)).mean()),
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
            by_rewrite={
                f"{low}_to_{high}": dict(
                    rescued=float((diff[..., i, k] > 0).mean()),
                    broken=float((diff[..., i, k] < 0).mean()),
                    net=float(diff[..., i, k].mean()),
                )
                for i, high in enumerate(FORMATS[:5])
                for k, low in enumerate(FORMATS[5:])
            },
        )
        d = x.mean((0, 2))
        v = vector(d.mean(0))
        old, margins = score(rules(), v, "v2")
        g23 = d[:, 2:5].mean(1) - d[:, 5:].mean(1)
        g = _gain(x)
        p3 = g[:, :, levels >= 7].mean((0, 2)) - g[:, :, levels <= 5].mean((0, 2))
        by_pe[pe] = dict(
            P1=old["gap"],
            P1_legacy=dict(point=old, margins=margins),
            P2=p2,
            P3=float(p3.mean()),
            J_by_height={
                str(h): vector(x[:, :, levels == h].mean((0, 1, 2))) for h in np.unique(levels)
            },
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


def depth_summary(a, b, heights, seed, draws):
    """Paired descriptive intervals. Keep the same block and height draws as primary()."""
    depths = (2, 3, 4, 6)
    sources = {"rope": a["rope"], "nope": a["nope"], "B_auc": b}
    # Draw all depths jointly so a change in a contrast includes its covariance.
    keys = [(key, i) for key in sources for i in range(len(depths))]
    obs = [sources[key][:, i] for key, i in keys]
    samples = paired_draws(obs, heights, seed, draws)
    tables = {
        k: np.concatenate((x.mean((0, 1))[None], boot))
        for k, x, boot in zip(keys, obs, samples, strict=True)
    }

    def interval(values):
        lo, hi = np.quantile(values[1:], [0.025, 0.975])
        return dict(estimate=float(values[0]), lo=float(lo), hi=float(hi))

    register = rules()
    _, proj = _contrast(register, "RoPE")
    b_rows = {}
    for i, d in enumerate((*depths, "equal_depth")):
        if d == "equal_depth":
            v = np.mean([tables["B_auc", k] for k in range(4)], axis=0)
            by_seed = b.mean((1, 2))
        else:
            v = tables["B_auc", i]
            by_seed = b[:, i].mean(1)
        point, margins = score(register, vector(v[0]), "RoPE")
        differences = v @ proj
        b_rows[str(d)] = dict(
            formats=vector(v[0]),
            point=point,
            by_block=[vector(row) for row in by_seed],
            intervals={f: interval(v[:, k]) for k, f in enumerate(FORMATS)},
            directions={pair: interval(differences[:, k]) for k, pair in enumerate(margins)},
        )
    contrasts = {}
    changes = {}
    for key in sources:
        v = np.stack([tables[key, i] for i in range(4)])

        def gap(f, g):
            return v[..., FORMATS.index(f)] - v[..., FORMATS.index(g)]

        h_a = gap("H", "A")
        n_h = gap("N", "H")
        p9 = v[..., 2:5].mean(-1) - v[..., 5:].mean(-1)
        changes[key] = n_h[3] - n_h[2]
        contrasts[key] = dict(
            H_A_2_minus_3=interval(h_a[0] - h_a[1]),
            P9_2_minus_3=interval(p9[0] - p9[1]),
            N_H_6_minus_4=interval(changes[key]),
            N_H_reversal=bool(n_h[2, 0] > 0 and n_h[3, 0] < 0),
            by_depth={
                str(d): dict(
                    H_A=interval(h_a[i]),
                    N_H=interval(n_h[i]),
                    JI_JF=interval(gap("JI", "JF")[i]),
                    P9=interval(p9[i]),
                )
                for i, d in enumerate(depths)
            },
        )
    contrasts["N_H_6_minus_4_rope_minus_nope"] = interval(changes["rope"] - changes["nope"])
    return b_rows, contrasts
