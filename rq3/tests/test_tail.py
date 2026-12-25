"""Synthetic fixed-budget counterexamples. No study inputs or model access."""

import json

import numpy as np
import pytest

from rq3.analysis import FORMATS, HEIGHTS, IMPLICIT, _h4, _natural
from rq3.inference import resample, score
from rq3.models import DEADLINES, OUTPUT_CAP

SEED = 813
DRAWS = 217


def _row(h, i, fmt, q, t, *, cap=100, channel="counted", cut=False):
    source = 10 + int(fmt == "H")
    o = cap if cut else t + 2
    return dict(
        panel="natural" if i < 50 else "extra",
        h=h,
        block=f"{h}-{i:03d}",
        batch=i // 25,
        variant="base",
        query=q,
        fmt=fmt,
        answer="Yes",
        setting="gemma26-on",
        I=source,
        T=t,
        O=o,
        U=o + source,
        cap=cap,
        invalid=cut,
        correct=int(not cut),
        truncated=cut,
        channel=channel,
        missing=False,
    )


def test_sign_reversal_example_and_tipping_point():
    rows = []
    for h in HEIGHTS:
        for fmt in FORMATS:
            for q in range(4):
                cut = h >= 7 and fmt not in IMPLICIT and q % 2 == 1
                t = 50 if h < 7 else 90 if fmt in IMPLICIT else 100 if cut else 10
                rows.append(
                    _row(h, 0, fmt, q, t, cut=cut, channel="truncated_open" if cut else "counted")
                )
    out = _natural(rows, SEED, DRAWS, [])
    high, tail = out["high_minus_low"], out["tail"]
    assert high["G_T"]["estimate"] == 35
    assert high["G_C"]["estimate"] == high["G_C_open"]["estimate"] == -0.5
    assert "p" not in high["G_C"]
    assert out["curve"][8]["T_implicit"]["estimate"] == 90
    assert out["curve"][8]["T_explicit"]["estimate"] == 55
    assert tail["negative_weight"] == 0.5 and tail["positive_weight"] == 0
    assert tail["tipping_K"] == 70
    assert high["G_T"]["estimate"] - 90 * tail["negative_weight"] == -10
    assert tuple(tail["by_K"]) == (4096, 8192, 16384, 32768)
    for k, scenario in tail["by_K"].items():
        assert scenario["min"]["estimate"] == 35 - k / 2
        assert scenario["max"]["estimate"] == 35
        assert scenario["robust"] is None  # incomplete design, degenerate replicates


def test_unknown_channel_missing_receipt_and_closed_cap_use_different_bounds():
    rows = {(h, f, q): _row(h, 0, f, q, 0) for h in HEIGHTS for f in FORMATS for q in range(4)}
    # Positive weights: shallow explicit, deep implicit. Ignore stale fields on missing rows.
    rows[4, "N", 0].update(missing=True, T=8, O=10)
    rows[8, "JC", 0].update(truncated=True, T=None, O=100, U=110, channel="unexpected")
    # A measured open cap has a tail even if the observed body was empty.
    rows[4, "A", 1].update(truncated=True, O=100, U=110, channel="truncated_open")
    # Closed cuts and unknown T on an ordinary stop add no possible extra thinking.
    rows[8, "N", 1].update(truncated=True, O=100, U=110, channel="empty")
    rows[8, "H", 2].update(T=None, O=33, U=44, channel="unexpected")
    rows[6, "N", 1].update(missing=True)
    out = _natural(list(rows.values()), SEED, DRAWS, [])
    high, tail = out["high_minus_low"], out["tail"]
    assert high["G_C"]["estimate"] is None and high["G_C_open"]["estimate"] is None
    assert high["G_C_min"]["estimate"] == pytest.approx(-1 / 40)
    assert high["G_C_max"]["estimate"] == pytest.approx(0)
    assert high["G_C_open_min"]["estimate"] == pytest.approx(-1 / 24)
    assert high["G_C_open_max"]["estimate"] == pytest.approx(1 / 40)
    assert high["C_A-H"]["estimate"] == pytest.approx(-1 / 8)
    assert high["C_N-NH_max"]["estimate"] == pytest.approx(1 / 8)
    assert tail["theta_range"] == pytest.approx([-33 / 40, 100 / 40 + 100 / 24])
    assert tail["tipping_K"] is None
    for k in DEADLINES:
        scenario = tail["by_K"][k]
        assert scenario["min"]["lower"] == pytest.approx(-33 / 40 - k / 24)
        assert scenario["max"]["upper"] == pytest.approx((100 + k) * (1 / 40 + 1 / 24))


def test_h2_recomputes_joint_worst_endpoint_inside_each_tree_draw():
    rows, values, heights = [], [], []
    for h in HEIGHTS:
        for i in range(1 + h % 3):
            heights.append(h)
            sign = 2.5 if h >= 7 else -2.5 if h <= 5 else 0
            # Only explicit formats can be cut. The costs and cap rates are correlated.
            fraction = (i + 1) / 4
            values.append([sign * (20 + i), -sign * fraction, max(sign, 0) * fraction])
            for f in FORMATS:
                for q in range(4):
                    cut = f not in IMPLICIT and q <= i
                    rows.append(
                        _row(
                            h,
                            i,
                            f,
                            q,
                            40 + i if f in IMPLICIT else 20,
                            cut=cut,
                            channel="truncated_open" if cut else "counted",
                        )
                    )
    out = _natural(rows, SEED, DRAWS, [])
    point, reps = resample(values, heights, SEED, DRAWS)
    d = out["high_minus_low"]["G_C"]
    assert d["estimate"] == pytest.approx(point[1])
    assert d["ci95"] == pytest.approx(np.quantile(reps[:, 1], [0.025, 0.975]))
    for k in DEADLINES:
        bound = out["tail"]["by_K"][k]["min"]
        assert bound["lower"] == pytest.approx(np.quantile(reps[:, 0] - k * reps[:, 2], 0.0125))


def test_four_contributions_rescues_and_paired_stressed_ratio():
    rows = []
    for i in range(4):
        for f in "AH":
            # The two formats' receipt order differs.
            for q in range(4) if f == "A" else reversed(range(4)):
                cut = q == 0 and i in ((1, 3) if f == "A" else (2, 3))
                r = _row(8, i, f, q, 18 if f == "A" else 10, cut=cut)
                if i == 3 and f == "A" and q == 1:
                    r["correct"] = 0  # rescuing all of A's cuts cannot repair this tree
                rows.append(r)
    out = _h4(rows, SEED, DRAWS)
    json.dumps(out, allow_nan=False)
    question, tree = (out["decomposition"][key] for key in ("question", "tree"))
    for level, expected in ((question, [91, 87, -81, -1]), (tree, [0, 1, -1, 0])):
        groups = level["groups"]
        parts = [
            groups[k]["contribution"]["estimate"] for k in ("neither", "A_only", "H_only", "both")
        ]
        assert parts == pytest.approx(np.asarray(expected) / level["n"])
        assert sum(parts) == pytest.approx(level["total"]["estimate"])
        assert groups["A_only"]["share"]["estimate"] - groups["H_only"]["share"][
            "estimate"
        ] == pytest.approx(level["C_A_minus_H"]["estimate"])
    assert question["total"]["estimate"] == out["costs"]["saved_total"]["estimate"]
    assert tree["total"]["estimate"] == out["H_minus_A"]["estimate"]
    assert question["A_cap_H_correct"]["count"] == question["H_cap_A_correct"]["count"] == 1
    assert question["both_valid"]["coverage"]["count"] == 13
    assert question["both_correct"]["coverage"]["count"] == 12
    assert question["both_correct"]["conditional_saved_total"]["estimate"] == 7
    assert tree["J_H_ceiling_from_known_caps"] == 0.5
    pro = out["pro_A"]
    assert pro["J_A_plus"]["estimate"] == 0.75
    assert pro["H_minus_A_plus"] == score([0, 0, -1, 0], [8] * 4, paired=True)
    assert pro["H_minus_A_plus"]["sparse"]
    assert pro["tipping_K"] == pytest.approx(6 / 0.125)
    values = [[30, 23, 0], [50, 23, 0], [30, 45, 0.25], [50, 45, 0.25]]
    _, reps = resample(values, [8] * 4, SEED, DRAWS)
    for k in DEADLINES:
        ratio = pro["by_K"][k]["U_H_over_A"]
        expected = (reps[:, 1] + k * reps[:, 2]) / reps[:, 0]
        assert ratio["estimate"] == pytest.approx((34 + k / 8) / 40)
        assert ratio["upper"] == pytest.approx(np.quantile(expected, 0.9875))


def test_paired_missing_receipts_preserve_bounds_and_known_failures():
    rows = [_row(6, i, f, q, 8) for i in range(2) for f in "AH" for q in range(4)]
    rows[0].update(missing=True, truncated=True, invalid=True)
    rows[1].update(correct=0)  # fixes J_A and J_A_plus even with the missing question
    rows[-1].update(missing=True)
    out = _h4(rows, SEED, DRAWS)
    json.dumps(out, allow_nan=False)
    assert out["passed"] is None and out["n"] == 0
    q = out["decomposition"]["question"]
    assert q["n"] == 8 and q["unknown_cap_pairs"] == 2
    assert q["A_cap_H_correct"]["range"] == pytest.approx([0, 1 / 8])
    assert q["C_A_minus_H"]["range"] == pytest.approx([-1 / 8, 1 / 8])
    assert q["both_correct"]["conditional_saved_total"]["estimate"] is None
    assert out["J_A_score"]["estimate"] == 0.5
    pro = out["pro_A"]
    assert pro["J_A_plus"]["estimate"] == 0.5
    assert pro["H_minus_A_plus"]["range"] == [0, 0.5]
    assert pro["tipping_K"] is None
    for k, scenario in pro["by_K"].items():
        ratio = scenario["U_H_over_A"]
        assert ratio["estimate"] is None
        assert ratio["range"] == pytest.approx(
            [(7 * 21 + 11) / (7 * 20 + 110), (7 * 21 + 111 + k) / (7 * 20 + 10)]
        )
        assert scenario["robust"] is None


def test_optimistic_rescue_can_fail_without_changing_primary_h4_vote():
    rows = []
    for h in HEIGHTS:
        for i in range(240):
            for f in "AH":
                for q in range(4):
                    cut = i < 10 and q == 0 and f == "A"
                    r = _row(h, i, f, q, 18 if f == "A" else 10, cap=OUTPUT_CAP, cut=cut)
                    if f == "H" and q == 0 and 10 <= i < 16:
                        r["correct"] = 0
                    rows.append(r)
    out = _h4(rows, SEED, DRAWS)
    assert out["passed"] is True and all(out["criteria"].values())
    assert out["J_A_score"]["decision_lower"] < 0.95
    pro = out["pro_A"]
    assert pro["H_minus_A_plus"]["decision_lower"] < -0.02
    assert pro["no_H_tail"] and pro["tipping_K"] is None
    assert pro["by_K"][OUTPUT_CAP]["robust"] is False
    assert pro["by_K"][OUTPUT_CAP]["U_H_over_A"]["upper"] == pytest.approx(
        out["U_H_over_A"]["upper"]
    )


def test_no_negative_break_even_when_h_already_costs_more():
    rows = [
        _row(6, i, f, q, 8, cut=f == "H" and q == 0)
        for i in range(2)
        for f in "AH"
        for q in range(4)
    ]
    pro = _h4(rows, SEED, DRAWS)["pro_A"]
    assert pro["already_no_savings"] and pro["tipping_K"] is None
