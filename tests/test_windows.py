import pytest
from ci_rasp.rq2.windows import fixed


def _counts(*hits):
    return {1000 * i: v for i, v in enumerate(hits, 1)}


@pytest.mark.parametrize("current, passes", [(7600, True), (7599, False)])
def test_three_consecutive(current, passes):
    r = fixed(_counts(current, 7900, 7900), 3000)
    assert r["passed"] is passes and r["below_95"] is not passes
    assert r["first_pass"] == (2000 if passes else 3000)


def test_high_exemption_and_drop_boundaries():
    # 99.5% -> 97.4%. The raw loss is still reported.
    r = fixed(_counts(7960, 7960, 7792, 7792), 4000)
    assert r["passed"] and r["high_exempt"] and r["drop"] == 0.021
    assert r["tolerance"] == 0.03 and not r["drop_exceeded"]
    assert fixed(_counts(8000, 8000, 7760), 3000)["passed"]
    r = fixed(_counts(8000, 8000, 7759), 3000)
    assert r["drop_exceeded"] and not r["below_95"] and r["status"] == "UNSTABLE_FIXED"
    assert fixed(_counts(7760, 7760, 7600), 3000)["passed"]
    assert not fixed(_counts(7761, 7761, 7600), 3000)["passed"]
    r = fixed(_counts(8000, 8000, 7500), 3000)
    assert r["below_95"] and r["drop_exceeded"] and r["status"] == "BELOW_GATE_FIXED"
    assert not fixed(_counts(8000, 8000, 7500, 7800, 7800), 5000)["passed"]
    assert fixed(_counts(7600, 8000, 7600), 3000)["drop"] == 0


def test_fixed_uses_only_prefix_and_requires_valid_counts():
    all_hits = _counts(*([7550] * 21 + [7600] * 3))
    assert fixed(all_hits, 3000)["first_pass"] is None
    assert fixed(all_hits, 24000)["first_pass"] == 23000
    assert fixed(all_hits, 24000)["passed"]
    for invalid in (0.99, 7600.0, True, -1, 8001):
        with pytest.raises(ValueError):
            fixed(_counts(invalid, 7900, 7900), 3000)
    for tau in (2000, 3300, 25000):
        with pytest.raises(ValueError):
            fixed(all_hits, tau)
    del all_hits[17000]
    with pytest.raises(ValueError):
        fixed(all_hits, 24000)
