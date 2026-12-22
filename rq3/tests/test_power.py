import numpy as np
import pytest
from rq3 import power


def test_integer_scores_and_sparse_null():
    assert set(power.LAMBDAS) <= set(np.linspace(0, 1, 17))
    assert power.scaled_score({"N", "NH"}) == 6
    assert power.scaled_score({"N", "H", "JI"}) == 5
    assert power.scaled_score({"MD", "A", "JC", "JF"}) == -8
    pos = np.ones((1, 5), dtype=int)
    neg = np.zeros_like(pos)
    assert power.log_e(pos.sum(1), neg.sum(1), 5, 8)[0] < np.log(80)
    prob = power.cdf_at_zero(pos, neg, 5, 8)
    assert prob[0] == pytest.approx((49 / 50) ** 250, abs=1e-11)


def test_bootstrap_exact_stratum_symmetry():
    a = np.full((1, 5), 25)
    from math import comb

    assert power.cdf_at_zero(a, a, 6, 6)[0] == pytest.approx(
        0.5 + 0.5 * comb(250, 125) / 2**250, abs=1e-10
    )
    assert power.cdf_at_zero(a * 0, a * 0, 6, 6)[0] == pytest.approx(1)
