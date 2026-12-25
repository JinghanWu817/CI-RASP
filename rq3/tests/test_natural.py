"""B1 numerical fixtures. No input files, panel generation or model access."""

import json
import math

import numpy as np
import pytest

from rq3.analysis import DIRECTIONS, FORMATS, IMPLICIT, _device, _h1, summarize
from rq3.inference import resample
from rq3.natural import (
    _costs,
    _rematch,
    burden,
    common_support,
    same_height,
    tree_weights,
)
from rq3.power import log_e

SEED = 923


def _rows(heights, size, setting="qwen36-on"):
    for h in heights:
        for i in range(size):
            for f in FORMATS:
                for q in range(4):
                    t = (3 * h + i % 4 if f in IMPLICIT else 100) - h * (f == "N")
                    source = 14 + (h if f == "H" else 2 if f == "NH" else 0)
                    yield dict(
                        panel="natural",
                        block=f"{h}-{i}",
                        h=h,
                        variant="base",
                        setting=setting,
                        src="s",
                        dst="t",
                        query=q,
                        answer="Yes" if q % 2 else "No",
                        fmt=f,
                        I=source,
                        T=t,
                        O=t + 2,
                        U=source + t + 2,
                        correct=1,
                        cap=300,
                    )


def test_ten_disagreements_and_mixture_are_separate_from_sparse_review():
    rows = list(_rows(range(4, 9), 50, "gemma26-off"))
    for r in rows:
        r["distance"] = 10 - (r["fmt"] in ("N", "NH"))
        if int(r["block"].split("-")[1]) < 2:
            r["correct"] = int(r["fmt"] in ("N", "NH", "H", "JI"))
    out = _h1(rows, SEED, 500)
    assert out["discordant_trees"] == 10
    assert out["status"] == "PASS" and out["passed"]
    assert out["mixture_e"] == pytest.approx(math.exp(log_e(10, 0, 8, 8)))
    assert out["e_passed"]
    assert [out[k]["hits"] for k in ("B12", "B6", "B2", "without_named")] == [8, 6, 2, 8]
    assert out["random_gain"]["estimate"] == pytest.approx(20 * out["P"]["estimate"] / 56)
    assert out["gain_vs_named_first"]["estimate"] == pytest.approx(2 * 10 / (56 * 250))
    assert out["gain_vs_actual_distance"]["estimate"] == pytest.approx(8 * 10 / (56 * 250))
    for r in rows:
        if r["block"] == "4-0":
            r["correct"] = 1
    out = _h1(rows, SEED, 500)
    assert out["discordant_trees"] == 9 and out["e_passed"]
    assert out["passed"] is None and out["status"] == "REVIEW"


def test_positive_height_contrast_can_have_negative_absolute_savings():
    rows = list(_rows(range(4, 9), 50))
    out = summarize(rows, draws=60)["settings"]["qwen36-on"]
    assert out["H2-N"]["passed"] and out["H4"]["passed"] is None
    z = out["H2-N"]["natural"]
    assert all(z["curve"][h]["G_T"]["estimate"] < 0 for h in range(4, 9))
    d = z["high_minus_low"]
    assert d["G_T"]["estimate"] == pytest.approx(9.6)
    assert d["xml"]["estimate"] == pytest.approx(12)
    assert d["xml_input"]["estimate"] == pytest.approx(-3)
    assert d["JF-JI"]["estimate"] == d["JC-JI"]["estimate"] == pytest.approx(9)
    assert z["overall"]["extra_input_H_A"]["estimate"] == pytest.approx(6)
    assert z["overall"]["extra_input_NH_N"]["estimate"] == pytest.approx(2)
    for key, result in z["savings"].items():
        v = {f: np.mean([r[key] for r in rows if r["fmt"] == f]) for f in FORMATS}
        diffs = [v[g] - v[f] for f, g in DIRECTIONS]
        assert result["estimate"] == pytest.approx(np.mean(diffs))
        assert result["range"] == pytest.approx([np.mean(diffs)] * 2)
        assert result["hits"] == sum(x > 0 for x in diffs)
        assert result["estimate"] < 0


def test_tree_error_mode_gap_and_height_interaction():
    on = list(_rows(range(4, 9), 1))
    off = [
        dict(
            x,
            setting="qwen36-off",
            T=None,
            correct=int(not (x["h"] >= 7 and x["fmt"] in IMPLICIT and x["query"] == 1)),
        )
        for x in on
    ]
    z = summarize(on + off, draws=10)["settings"]["qwen36-on"]["H2-N"]["natural"]
    interaction = z["on_minus_off"]
    assert interaction["G_correct"]["estimate"] == pytest.approx(0.1)
    assert interaction["G_error_J"]["estimate"] == pytest.approx(-0.4)
    assert interaction["high_minus_low"]["G_error_J"]["estimate"] == pytest.approx(-1)
    assert "G_T" not in interaction
    assert interaction["G_error_J_min"]["estimate"] == pytest.approx(-0.4)
    assert interaction["G_error_J_max"]["estimate"] == pytest.approx(-0.4)


def test_extra_only_height_check_and_qwen_h4_without_other_panels():
    rows = []
    for h in range(4, 9):
        for i in range(240):
            for f in "AH":
                for q in range(4):
                    extra = i >= 50
                    t = 30 if f == "H" else (50 + h) if extra else 200 - h
                    rows.append(
                        dict(
                            panel="extra" if extra else "natural",
                            block=f"{h}-{i}",
                            h=h,
                            variant="base",
                            setting="qwen36-on",
                            query=q,
                            fmt=f,
                            batch=i // 25,
                            T=t,
                            I=20,
                            O=t + 1,
                            U=t + 21,
                            correct=1,
                        )
                    )
    result = summarize(rows, draws=50)
    qwen = result["settings"]["qwen36-on"]
    assert qwen["H2-N"]["passed"] is None
    assert qwen["H4"]["passed"] and qwen["H4"]["n"] == 1200
    assert qwen["H4"]["extra_high_minus_low"]["saved_total"]["estimate"] == pytest.approx(3)
    assert result["replication"]["H4"]["qwen36"] is True
    assert result["replication"]["H4"]["all_three"] is None


def test_same_session_retry_never_contributes_device_time():
    rows = [
        dict(batch=0, block=i // 4, query=i % 4, fmt=f, session="x", device_seconds=2, attempts=1)
        for i in range(100)
        for f in "AH"
    ]
    assert _device(rows, SEED, 20)["clean_pairs"] == 1
    rows[1]["attempts"] = 2
    assert _device(rows, SEED, 20)["clean_pairs"] == 0


def test_adjacent_windows_and_fixed_effects_do_not_mix_negative_lca():
    row = dict(levels=[1, 2, 3, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8], t=3, s=5)
    assert burden(row) == (0, -1, "left")
    assert burden(dict(row, t=2, s=4)) == (0, 1, "right")
    assert burden(dict(row, t=1, s=7)) == (1, None, "unavailable")
    qs = []
    for i in range(8):
        for inside in (0, 1):
            for outside in (0, 1):
                label = len(qs)
                value = 40 * (i % 2) + 5 * inside + 3 * outside
                qs.append(
                    dict(
                        tree=label,
                        answer="No",
                        h=7,
                        src_depth=4,
                        dst_depth=2,
                        lca=1 + i % 2,
                        levels=[3, 4 + outside, 3, 2, 4 + inside, 4, 7],
                        t=3,
                        s=5,
                        gap=(value, value, value),
                    )
                )
    w = tree_weights([7] * len(qs), SEED, 30)
    out = same_height(qs, w)
    assert out["positive"]["paired_windows"]["status"] == "unsupported"
    result = out["negative"]["paired_windows"]
    assert result["support"]["cells"] == 2
    assert result["B_in"]["estimate"] == pytest.approx(5)
    assert result["B_out"]["estimate"] == pytest.approx(3)
    assert result["B_in_minus_out"]["ci95"] == pytest.approx([2, 2])
    qs[0]["gap"] = (None, 0, 15)
    result = same_height(qs, w)["negative"]["paired_windows"]
    assert result["status"] == "unresolved"
    assert result["B_in"]["range"][0] < result["B_in"]["range"][1]


def test_whole_tree_counts_reproduce_inference_chunking():
    heights = [4, 7, 4, 4, 7]
    w = tree_weights(heights, SEED, 2050)
    assert np.all(w[:, 0] == 1)
    _, reference = resample(np.eye(5), heights, SEED, 2050)
    assert np.allclose(w[:, 1:].T / [6, 4, 6, 6, 4], reference)


def test_joint_calipers_maximize_cardinality_before_distance_and_rematch():
    assert np.isfinite(_costs([[2, 95, 9]], [[5, 100, 11]])[0, 0])
    assert np.isinf(_costs([[2, 95, 9]], [[6, 100, 11], [5, 101, 11], [5, 100, 12]])).all()
    cost = np.array([[0.1, 2.9], [2.9, np.inf]])
    left = np.array([[1, 2, 0], [1, 0, 2]])
    right = np.array([[1, 1, 0], [1, 1, 2]])
    a, b, point = _rematch(cost, left, right)
    assert set(zip(*point)) == {(1, 0), (0, 1)}
    assert np.array_equal(a.sum(0), [2, 2, 0]) and np.array_equal(a.sum(0), b.sum(0))


def test_coverage_and_rematching_use_preanswer_features_in_every_draw():
    rows = []
    for tree, (h, span, value) in enumerate([(4, 1, 1), (4, 3, 7), (8, 1, 11), (8, 5, 25)]):
        t = {f: (0, 0, 0) for f in FORMATS}
        t["A"] = (value, value, value)
        rows.append(
            dict(
                tree=tree,
                h=h,
                span=span,
                src_depth=3,
                dst_depth=2,
                answer="Yes",
                T=t,
                distance={f: 10 for f in FORMATS},
                gap=(value, value, value),
            )
        )
    # Second draw only has span 1 vs 5. It cannot be rescued by relaxing the caliper.
    w = np.array([[1, 0, 2], [1, 2, 0], [1, 2, 0], [1, 0, 2]])
    z = common_support(rows, w, FORMATS)
    json.dumps(z, allow_nan=False)
    assert z["coverage"]["before"]["high"]["trees"] == 2
    assert z["coverage"]["after"]["high"]["questions"] == 1
    assert z["equal_cell_delta"] == pytest.approx(7)
    assert z["effect"]["valid_draws"] == 0
    matched = z["matched"]["H-A"]
    assert matched["n"] == 2 and matched["trees"] == [2, 2]
    assert matched["high_minus_low_savings"]["estimate"] == pytest.approx(14)
    assert matched["supported_draws"] == 1
    assert "ci95" not in matched["high_minus_low_savings"]
    # Restrict to a draw where the optimal partner has changed.
    z = common_support(rows, w[:, :2], FORMATS)
    assert z["matched"]["H-A"]["high_minus_low_savings"]["ci95"] == pytest.approx([4, 4])


@pytest.mark.parametrize("missing", [True, False])
def test_h2_midpoint_without_observed_thinking_keeps_contrast_unresolved(missing):
    rows = list(_rows(range(4, 9), 50))
    midpoint = next(r for r in rows if r["h"] == 6 and r["fmt"] == "A")
    midpoint.update(missing=missing, T=None)
    result = summarize(rows, draws=60)["settings"]["qwen36-on"]["H2-N"]
    panel = result["natural"]
    assert panel["curve"][6]["G_T"]["estimate"] is None
    assert panel["high_minus_low"]["G_T"]["estimate"] == pytest.approx(9.6)
    assert result["passed"] is None
    assert not panel["complete"] and panel["incomplete"] == 1
    assert all(s["robust"] is None for s in panel["tail"]["by_K"].values())
