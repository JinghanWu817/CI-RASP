"""Standalone H1 design sensitivity, no model runs or study inputs.

Exact conditional (infinite inner resample) percentile benchmark via finite
Fourier inversion, plus the 20k-draw version with exact zero handling. Only
binary tree winners or complete ties are simulated. No fitted parameters.
"""

import json
import math
import numpy as np
from .analysis import DIRECTIONS, FORMATS

LAMBDAS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0)
ALPHA = 1 / 80
DRAWS = 20000


def contrasts(winners):
    return np.array([int(i in winners) - int(j in winners) for i, j in DIRECTIONS])


def scaled_score(winners):
    z = int(contrasts(winners).sum())
    assert z % 2 == 0 and abs(z) <= 16
    return z // 2


def log_e(pos, neg, a, b):
    """E = mean_lambda product_i (1 + lambda X_i), X_i = 10 P_i / 8."""
    logs = []
    for lam in LAMBDAS:
        loss = np.where(neg == 0, 0.0, -np.inf) if lam * b == 8 else neg * math.log1p(-lam * b / 8)
        logs.append(pos * math.log1p(lam * a / 8) + loss)
    return np.logaddexp.reduce(logs, axis=0) - math.log(len(logs))


def cdf_at_zero(pos, neg, a, b):
    """Distribution of sum, conditional on 5 height-specific counts out of 50.

    One tree score in {a,0,-b}. The shifted polynomial has degree
    250*(a+b)/gcd(a,b); no circular alias. Cache each height law.
    """
    g = math.gcd(a, b)
    a, b = a // g, b // g
    n = 1 << (250 * (a + b)).bit_length()
    indices = np.unique((pos * 51 + neg).ravel())
    c = np.zeros((len(indices), n))
    p, m = divmod(indices, 51)
    c[:, 0] = m / 50
    c[:, b] = 1 - (p + m) / 50
    c[:, a + b] = p / 50
    table = np.fft.rfft(c) ** 50
    codes = np.searchsorted(indices, pos * 51 + neg)
    out = []
    for start in range(0, len(codes), 128):
        segment = codes[start : start + 128]
        poly = table[segment[:, 0]].copy()
        for k in range(1, 5):
            poly *= table[segment[:, k]]
        out.append(np.fft.irfft(poly)[:, : 250 * b + 1].sum(axis=1))
    return np.clip(np.concatenate(out), 0, 1)


def study(n=20000, seed=57182):
    rng = np.random.default_rng(seed)
    # tuples specify two possible winning sets. All remaining trees are ties.
    core = {"N", "H", "JI"}
    named = {"N", "NH"}
    nonmd = {"N", "NH", "H", "JI"}
    cases = [
        ("sparse", core, set(FORMATS) - nonmd, 0.024375, [0, 0.005, 0.01]),
        ("named", named, set(FORMATS) - named, 0.25, [0, 0.02, 0.04, 0.06, 0.08, 0.10]),
        ("broad", nonmd, set(FORMATS) - nonmd, 0.4, [0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]),
    ]
    results = []
    for name, plus, minus, rate, effects in cases:
        a, b = scaled_score(plus), -scaled_score(minus)
        for effect in effects:
            p = (10 * effect + b * rate) / (a + b)
            m = rate - p
            x = rng.multinomial(50, [p, m, 1 - rate], (n, 5))
            pos, neg = x[:, :, 0], x[:, :, 1]
            xp, xm = pos.sum(1), neg.sum(1)
            hits = (xp[:, None] * contrasts(plus) + xm[:, None] * contrasts(minus) > 0).sum(1) >= 11
            loge = log_e(xp, xm, a, b)
            q = cdf_at_zero(pos, neg, a, b)
            # For np.quantile(.0125), 250 of 20,000 at or below zero is
            # the interpolation boundary. Resolve exact ties by drawing the
            # full conditional count distribution only at this boundary.
            count = rng.binomial(DRAWS, q)
            passed = count < 250
            for idx in np.flatnonzero(count == 250):
                # Upper neighbour is positive, lower may be strictly negative.
                # Use the same conditional law for both nearest order stats.
                if xm[idx] == 0:
                    passed[idx] = True
                    continue
                dist = np.array([1.0])
                for l, r in zip(pos[idx], neg[idx], strict=True):
                    pmf = np.zeros(a + b + 1)
                    pmf[0], pmf[b], pmf[-1] = r / 50, 1 - (l + r) / 50, l / 50
                    for _ in range(50):
                        dist = np.convolve(dist, pmf)
                lo, hi = dist[: 250 * b + 1], dist[250 * b + 1 :]
                lo_max = (
                    np.searchsorted(np.cumsum(lo), lo.sum() * rng.random() ** (1 / 250)) - 250 * b
                )
                hi_min = 1 + np.searchsorted(
                    np.cumsum(hi), hi.sum() * (1 - rng.random() ** (1 / 19750))
                )
                passed[idx] = (lo_max + 79 * hi_min) > 0
            # Each simulated winner law is iid over the height strata. Exactly
            # degenerate data have no directional evidence under the benchmark.
            constant = ((x == 50).any(axis=2)).all(axis=1)
            decision = passed & ~constant & hits
            results.append(
                dict(
                    family=name,
                    mean=effect,
                    share=rate,
                    sd=math.sqrt((a * a * p + b * b * m) / 100 - effect**2),
                    p_plus=p,
                    p_minus=m,
                    percentile_20k=float(decision.mean()),
                    percentile_limit=float((hits & ~constant & (q < ALPHA)).mean()),
                    mixture_e=float((hits & (loge >= math.log(80))).mean()),
                    sparse_hold=float((decision & ((xp + xm) >= 10)).mean()),
                    hits=float(hits.mean()),
                )
            )
    return dict(
        seed=seed,
        panels_per_cell=n,
        unit="250 trees, 5 x 50",
        alpha=ALPHA,
        lambdas=LAMBDAS,
        inner_draws=DRAWS,
        results=results,
    )


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
