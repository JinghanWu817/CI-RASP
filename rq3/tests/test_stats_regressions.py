"""CPU-only counterexamples from the RQ3 audit. All outcomes here are synthetic."""

from math import comb
import pytest
from rq3.analysis import FORMATS, _h1, _h4, _metrics, _delta, _natural
from rq3.architecture import _heterogeneity
from rq3.inference import integer_bootstrap, resample

SEED = 73313


def _answers(success):
    return [
        dict(
            block=f"{h}-{i:02d}",
            h=h,
            variant="base",
            query=q,
            fmt=f,
            correct=int(success(h, i, f)),
        )
        for h in range(4, 9)
        for i in range(50)
        for q in range(4)
        for f in FORMATS
    ]


def test_zero_percentile_must_not_pass():
    n = [3, 8, 3, 0, 0]
    rows = _answers(lambda h, i, f: i >= n[h - 4] or ((f in ("N", "NH")) == (h <= 5)))
    # 99 negative and 262 nonpositive numerators in these 20k draws.
    h1 = _h1(rows, SEED, 20_000)
    assert h1["hits"] == 12
    assert h1["P"]["lower"] == 0
    assert h1["P"]["estimate"] == pytest.approx(8 * 0.6 / 250)
    assert h1["passed"] is False
    assert h1["sparse_review_required"] is False
    assert h1["pairs"]["N-H"]["net"] == 8 / 250


def test_integer_resamples_use_the_same_weights_with_unequal_height_counts():
    import numpy as np

    labels = [4, 4, 5, 5, 5, 6, 6, 6, 6]
    numerators = [-2, 3, -3, 3, 0, 0, 0, 1, 1]
    out = integer_bootstrap(numerators, labels, 20, SEED, 2359)
    point, common = resample(np.array(numerators)[:, None] / 20, labels, SEED, 2359)
    assert out["estimate"] == pytest.approx(point[0])
    assert out["numerator"] == 12 and out["denominator"] == 720
    assert [out["lower"], out["upper"]] == pytest.approx(np.quantile(common, [0.0125, 0.9875]))
    assert out["ci95"] == pytest.approx(np.quantile(common, [0.025, 0.975]))


def test_sparse_null_failure_is_visible_in_percentile_diagnostic():
    # The percentile benchmark survives beside the prospective review rule.
    p, q = 0.015, 0.009375
    assert p * 0.5 - q * 0.8 == 0
    prob = sum(comb(250, i) * p**i * (1 - p - q) ** (250 - i) for i in range(5, 10))
    assert prob == pytest.approx(0.0307277669)
    rows = _answers(lambda h, i, f: i > 0 or f in ("N", "H", "JI"))
    h1 = _h1(rows, SEED, 20_000)
    assert h1["discordant_trees"] == 5 and h1["sparse_disagreement"]
    assert h1["hits"] == 12 and h1["P"]["lower"] == 0.002
    assert h1["percentile_passed"] is True
    assert h1["passed"] is None and h1["status"] == "REVIEW"
    assert h1["sparse_review_required"] is True


def _cost_rows(panel, block, h, formats):
    return [
        dict(
            panel=panel,
            h=h,
            block=block,
            variant="base",
            query=q,
            fmt=f,
            I=10,
            T=9,
            O=10,
            U=20,
            correct=1,
            missing=False,
            cap=40,
            batch=0,
            answer="Yes",
        )
        for f in formats
        for q in range(4)
    ]


def _miss(row):
    row.update(T=None, O=None, U=None, correct=None, missing=True)


def test_missing_cost_has_support_from_request_specific_cap_and_verified_output():
    baseline = _cost_rows("natural", "b", 4, FORMATS)
    measured = _metrics(baseline)
    first, last = baseline[0], baseline[-1]
    _miss(last)
    m = _metrics(baseline)
    assert m["G_T"] is None and m["G_T_min"] == pytest.approx(-9 / 12)
    assert m["G_T_max"] == pytest.approx(31 / 12)
    assert m["G_U_max"] == pytest.approx(30 / 12)
    assert m["G_O_min"] == pytest.approx(-10 / 12)
    first.update(T=None)
    m = _metrics(baseline)
    assert m["G_T_min"] == pytest.approx(-9 / 12 - 1 / 20)
    assert m["G_T_max"] == pytest.approx(31 / 12 + 9 / 20)
    assert _delta(measured, m)["G_T_min"] == pytest.approx(-m["G_T_max"])
    assert _delta(measured, m)["G_O_max"] == pytest.approx(-m["G_O_min"])
    full = [row for h in range(4, 9) for row in _cost_rows("natural", str(h), h, FORMATS)]
    _miss(full[0])
    gap = _natural(full, SEED, 20, [])["high_minus_low"]
    # Two negations (explicit format, low height) make N's coefficient positive.
    assert gap["G_T_min"]["estimate"] == pytest.approx(-9 / 40)
    assert gap["G_T_max"]["estimate"] == pytest.approx(31 / 40)
    assert gap["G_U_min"]["estimate"] == pytest.approx(-10 / 40)
    full[0].update(missing=False, T=9, O=10, U=20, correct=1)
    full[-1]["missing"] = True  # ignore stale observations when marked missing
    gap = _natural(full, SEED, 20, [])["high_minus_low"]
    assert gap["G_T"]["estimate"] is None
    assert gap["G_T_min"]["estimate"] == pytest.approx(-9 / 24)
    assert gap["G_T_max"]["estimate"] == pytest.approx(31 / 24)


def test_common_support_and_on_off_preserve_full_cost_ranges():
    full = [
        dict(row, src="s", dst="t", src_depth=3, dst_depth=2, span=5, distance=8)
        for h in range(4, 9)
        for row in _cost_rows("natural", str(h), h, FORMATS)
    ]
    off = [dict(x, T=None) for x in full]
    decode = full[-1]
    _miss(decode)
    out = _natural(full, SEED, 20, off)
    common = out["common_support"]
    assert common["equal_cell_delta"] is None
    assert common["equal_cell_delta_range"] == pytest.approx([-9 / 24, 31 / 24])
    pair = out["on_minus_off"]
    assert pair["G_U"]["estimate"] is None
    assert pair["G_U_min"]["estimate"] == pytest.approx(-10 / 60)
    assert pair["G_U_max"]["estimate"] == pytest.approx(30 / 60)


@pytest.mark.parametrize("idx", [0, 4])
def test_h4_complete_roster_bounds_numerator_and_denominator(idx):
    rows = [
        row
        for h in range(4, 9)
        for i in range(240)
        for row in _cost_rows("natural" if i < 50 else "extra", f"{h}-{i}", h, "AH")
    ]
    _miss(rows[idx])
    out = _h4(rows, SEED, 20)
    assert out["n"] == 1199 and out["passed"] is None
    observed = 1200 * 4 * 20
    expected = (
        [(observed - 10) / observed, (observed + 30) / observed]
        if idx == 4
        else [observed / (observed + 30), observed / (observed - 10)]
    )
    assert out["U_H_over_A_range"] == pytest.approx(expected)
    assert out["U_H_over_A"]["n"] == 1199


def test_paired_endpoint_flip_direction_split_and_missing_preserved():
    rows = []
    for i in range(2):
        for f in FORMATS:
            for j, kind in enumerate(("anchor", "source", "target", "tree")):
                rows.append(
                    dict(
                        panel="paired",
                        block=str(i),
                        h=5,
                        query=j,
                        variant="base",
                        fmt=f,
                        kind=kind,
                        answer="Yes" if j == 0 else "No",
                        span=(-1 if i + 1 == j else 1),
                        correct=int(i + 1 != j),
                    )
                )
    rows[1]["missing"] = True
    split = _h1(rows, SEED, 20, paired=True)["endpoint_flips"]["positive_anchor"]
    assert split["target_before_source"]["A"]["n"] == 2
    assert split["target_before_source"]["A"]["both"] == 1
    assert split["target_after_source"]["A"]["both"] == 0
    assert split["target_after_source"]["N"]["missing"] == 1
    assert split["target_after_source"]["N"]["both"] is None


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("n_visible", [2, 10])
def test_matched_effect_uses_equal_height_at_point_and_in_draws(short, n_visible):
    by, heights = {}, {}
    model_pair = ("qwen36-off", "qwen38-off") if short else ("gemma26-off", "gemma31-off")
    for h in range(4, 9):
        for i in range(50):
            b = f"{h}-{i}"
            heights[b] = h
            visible = i < (25 if h == 8 else n_visible)
            for q in range(4):
                for name in (*model_pair, "glm47-off", "granite30-off"):
                    by[name, b, q] = {
                        f: dict(
                            h=h,
                            dst_depth=2 + q // 2,
                            src_depth=4,
                            answer="Yes" if q % 2 else "No",
                            span=10 + q,
                            distance=100 + q,
                            vis_src="full",
                            vis_dst="full" if visible or f == "JF" else "none",
                            k_src=4 if f == "MD" and visible else 6,
                            k_dst=4,
                            correct=int(
                                name in model_pair
                                and f == ("MD" if short else "JI")
                                and visible == (h == 8)
                            ),
                        )
                        for f in ("JI", "JF", "MD", "H")
                    }
    out = _heterogeneity(by, heights, short, SEED, 100)
    g = out["groups"][model_pair[0]]
    assert g["n"] == 4 * (4 * n_visible + 25) and g["estimate"] == pytest.approx(-0.6)
    assert out["effect"]["estimate"] == pytest.approx(-0.6)
    if n_visible == 2:
        assert 0 < out["valid_draws"] < 100
        assert not out["tested"] and out["effect"]["p"] is None
    else:
        assert out["valid_draws"] == 100
        assert out["effect"]["ci95"] == pytest.approx([-0.6, -0.6])
