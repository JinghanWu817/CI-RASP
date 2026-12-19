"""Fixed mixed binding stability diagnostics on 8,000 questions."""

N = 8000
GATE = 7600  # 95%
HIGH = 7760  # 97%
STEP = 1000
CAP = 24000
WINDOWS = range(3 * STEP, CAP + 1, STEP)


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
    """Classify binding at a fixed point without changing the training duration."""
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
