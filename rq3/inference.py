"""Paired, design-stratified uncertainty estimates for RQ3. No I/O."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from statistics import NormalDist

import numpy as np

ALPHA = 0.0125


def holm(pvalues):
    """Adjust one named family. Untested hypotheses retain their slots."""
    result = dict.fromkeys(pvalues)
    largest = 0.0
    tested = sorted((p, key) for key, p in pvalues.items() if p is not None)
    for index, (p, key) in enumerate(tested):
        if not 0 <= p <= 1:
            raise ValueError("p outside [0,1]")
        largest = max(largest, min(1.0, (len(pvalues) - index) * p))
        result[key] = largest
    return result


def interval(estimate, samples):
    """Percentiles and a centered, positive-direction test of a zero effect."""
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not math.isfinite(estimate):
        raise ValueError("expected finite observations and a finite estimate")
    lower, lo, hi, upper = np.quantile(x, [ALPHA, 0.025, 0.975, 1 - ALPHA])
    degenerate = math.isclose(lower, upper, rel_tol=1e-12, abs_tol=1e-12)
    p = (1 + np.count_nonzero(x - estimate >= estimate - 1e-12)) / (1 + len(x))
    return dict(
        estimate=float(estimate),
        ci95=[float(lo), float(hi)],
        lower=float(lower),
        upper=float(upper),
        degenerate=degenerate,
        p=None if degenerate else float(p),
    )


def _weights(groups, seed, draws):
    """Use exactly the same block multiplicities for integer and continuous outcomes."""
    rng = np.random.default_rng(seed)
    for label in sorted(groups, key=str):
        indexes = groups[label]
        n = len(indexes)
        prob = np.full(n, 1 / n)
        for start in range(0, draws, 2048):
            counts = rng.multinomial(n, prob, size=min(2048, draws - start))
            yield indexes, start, counts


def integer_bootstrap(numerators, strata, scale, seed, draws):
    """Equal-stratum mean of integer contrasts divided by a common scale.

    Keep both the stratification and the linear quantile interpolation exact
    through the final division, including when two adjacent ranks straddle 0.
    """
    data = np.asarray(numerators)
    if (
        data.ndim != 1
        or not np.issubdtype(data.dtype, np.signedinteger)
        or not len(data)
        or len(data) != len(strata)
        or scale <= 0
        or draws < 1
    ):
        raise ValueError("expected signed integer contrasts, aligned strata and positive scale")
    groups = defaultdict(list)
    for i, label in enumerate(strata):
        groups[label].append(i)
    common = math.lcm(*(len(idx) for idx in groups.values()))
    denominator = scale * len(groups) * common
    if int(np.max(np.abs(data))) * len(groups) * common > np.iinfo(np.int64).max // 2:
        raise ValueError("stratum counts exceed integer contrast capacity")
    weighted = np.zeros(len(data), dtype=np.int64)
    for idx in groups.values():
        weighted[idx] = data[idx].astype(np.int64) * (common // len(idx))
    point = int(weighted.sum())
    samples = np.zeros(draws, dtype=np.int64)
    for idx, start, counts in _weights(groups, seed, draws):
        samples[start : start + len(counts)] += counts @ weighted[idx]
    samples.sort()

    def quantile(level):
        i, r = divmod((draws - 1) * level.numerator, level.denominator)
        total = (level.denominator - r) * int(samples[i])
        if r:
            total += r * int(samples[i + 1])
        return total / (denominator * level.denominator)

    alpha = Fraction(str(ALPHA))
    lower, upper = quantile(alpha), quantile(1 - alpha)
    p = (1 + int(np.count_nonzero(samples >= 2 * point))) / (1 + draws)
    return dict(
        n=len(data),
        estimate=point / denominator,
        numerator=point,
        denominator=denominator,
        ci95=[quantile(Fraction(1, 40)), quantile(Fraction(39, 40))],
        lower=lower,
        upper=upper,
        degenerate=lower == upper,
        p=None if lower == upper else p,
    )


def resample(values, strata, seed, draws):
    """Return point estimates and paired replicates, with one column per contrast.

    Row order within each stratum is the common block order across settings.
    Multinomial multiplicities are equivalent to sampling whole blocks with
    replacement. Chunking limits memory even with 1,200 paired H4 trees.
    """
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or len(data) != len(strata) or not len(data) or draws < 1:
        raise ValueError("nonempty aligned blocks, strata and positive draws required")
    groups = defaultdict(list)
    for i, label in enumerate(strata):
        groups[label].append(i)
    estimate = np.zeros(data.shape[1])
    replicates = np.zeros((draws, data.shape[1]))
    for idx, start, counts in _weights(groups, seed, draws):
        group = data[idx]
        if start == 0:
            estimate += group.mean(axis=0)
        replicates[start : start + len(counts)] += (counts @ group) / len(idx)
    return estimate / len(groups), replicates / len(groups)


def bootstrap(values, strata, *, seed=4000, draws=20000):
    point, samples = resample(np.asarray(values)[:, None], strata, seed, draws)
    return dict(n=len(values), **interval(point[0], samples[:, 0]))


def kl(z, b):
    if z == b:
        return 0.0
    if b in (0, 1):
        return math.inf
    return (z * math.log(z / b) if z else 0.0) + (
        (1 - z) * math.log((1 - z) / (1 - b)) if z != 1 else 0.0
    )


def bounded_p(n, z, bound):
    """Upper bound on the one-sided p-value for independent bounded blocks."""
    return math.exp(-n * kl(min(z, 1.0), bound)) if z > bound else 1.0


def _kl_lower(rate, n, alpha):
    a, b = 0.0, rate
    for _ in range(55):
        mid = (a + b) / 2
        if bounded_p(n, rate, mid) < alpha:
            a = mid
        else:
            b = mid
    return a


def _score_lower(counts, support, alpha):
    """Invert the multinomial score test of an equal-stratum mean.

    Tilt the MLE downward by multiplier lambda. In stratum h the restricted
    probabilities are empirical mass / (c_h + lambda * w_h * x / n_h),
    where x is shifted to start at zero. c_h normalizes the probabilities.
    When the lowest cell is unobserved the constrained MLE may add mass to
    it at c_h=0. The efficient score statistic is lambda * restricted SE.
    This reduces to Wilson for a single binary stratum.
    """
    n = counts.sum(axis=1)
    w = 1 / len(n)
    empirical = counts / n[:, None]
    x = support - support[0]
    point = float((empirical @ support).mean())
    if point <= support[0]:
        return float(support[0])
    critical = NormalDist().inv_cdf(1 - alpha)

    def evaluate(multiplier):
        penalty = multiplier * w / n[:, None] * x
        low = np.zeros((len(n), 1))
        high = np.ones_like(low)
        for _ in range(48):
            c = (low + high) / 2
            more = (empirical / (c + penalty)).sum(axis=1, keepdims=True) > 1
            low, high = np.where(more, c, low), np.where(more, high, c)
        prob = empirical / (high + penalty)
        prob[:, 0] += 1 - prob.sum(axis=1)
        means = prob @ x
        var = np.sum(prob * (x - means[:, None]) ** 2, axis=1)
        return multiplier * w * math.sqrt(max(0.0, float((var / n).sum()))), float(
            means.mean() + support[0]
        )

    lo, hi = 0.0, float(n.sum())
    while evaluate(hi)[0] < critical:
        hi *= 2
    for _ in range(44):
        mid = (lo + hi) / 2
        if evaluate(mid)[0] < critical:
            lo = mid
        else:
            hi = mid
    return evaluate(hi)[1]


def score(values, strata, *, paired=False):
    """Binary or matched difference intervals, with a sparse-cell safeguard.

    Also bound each discordant direction by KL inversion and use the union
    bound for their difference. For unequal cell sizes, 1/max(unit weight)
    is conservative by convexity of the log MGF. The safeguard is used at
    boundaries or for fewer than ten successes/failures or discordances.
    """
    support = np.array([-1.0, 0.0, 1.0] if paired else [0.0, 1.0])
    groups = defaultdict(list)
    for label, x in zip(strata, values, strict=True):
        if x not in support:
            raise ValueError("invalid score outcome")
        groups[label].append(x)
    counts = np.array([[group.count(x) for x in support] for group in groups.values()])
    sizes = counts.sum(axis=1)
    n = len(groups) * min(sizes)
    rates = (counts / sizes[:, None]).mean(axis=0)
    totals = counts.sum(axis=0)
    sparse = bool(min(totals) == 0 or (totals[0] + totals[-1] if paired else min(totals)) < 10)

    def conservative(r, a):
        if not paired:
            return _kl_lower(r[-1], n, a)
        return _kl_lower(r[-1], n, a / 2) + _kl_lower(1 - r[0], n, a / 2) - 1

    def bounds(a):
        left = _score_lower(counts, support, a)
        right = -_score_lower(counts[:, ::-1], -support[::-1], a)
        return [left, right]

    one, two = bounds(ALPHA), bounds(0.025)
    result = dict(
        n=len(values),
        estimate=float(rates @ support),
        ci95=two,
        lower=one[0],
        upper=one[1],
        sparse=sparse,
        method="stratified_score",
    )
    if sparse:
        result["conservative"] = dict(
            lower=conservative(rates, ALPHA),
            upper=(0 if paired else 1) - conservative(rates[::-1], ALPHA),
            ci95=[
                conservative(rates, 0.025),
                (0 if paired else 1) - conservative(rates[::-1], 0.025),
            ],
        )
    result["decision_lower"] = min(one[0], result.get("conservative", {}).get("lower", 1))
    return result
