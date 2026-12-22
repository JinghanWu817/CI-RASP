"""Synthetic counts only. No tokenizer, model, study generator or data inputs."""

import json
from statistics import NormalDist

import pytest

from rq3.analysis import (
    FORMATS,
    IMPLICIT,
    _device,
    summarize,
)
from rq3.inference import bootstrap, holm, score


def _row(panel, block, variant, query, f, t=20, **kwargs):
    defaults = dict(
        setting="gemma26-on",
        kind="anchor",
        correct=1,
        answer="Yes",
        h=8,
        src="s",
        dst="t",
        invalid=False,
        truncated=False,
        missing=False,
        seconds=0.5,
    )
    defaults.update(kwargs)
    return dict(
        panel=panel,
        block=block,
        variant=variant,
        query=query,
        fmt=f,
        T=t,
        I=50,
        O=t + 1,
        U=51 + t,
        **defaults,
    )


def _natural():
    for h in range(4, 9):
        for f in FORMATS:
            for q in range(4):
                yield _row(
                    "natural",
                    f"b{h}",
                    "base",
                    str(q),
                    f,
                    t=20 + h * (f in IMPLICIT),
                    h=h,
                    kind="natural",
                    answer="Yes" if q % 2 else "No",
                )


def test_stratified_pairs_holm_and_sparse_score():
    effect = bootstrap([1, 1, -1], ["a", "a", "b"], draws=100)
    assert effect["estimate"] == 0 and effect["degenerate"] and effect["p"] is None
    assert holm(dict(a=0.01, b=None, c=0.02)) == dict(a=0.03, b=None, c=0.04)
    z = NormalDist().inv_cdf(0.9875)
    strata = list(range(5)) * 40
    quality = score([1] * 200, strata)
    assert quality["lower"] == pytest.approx(200 / (200 + z * z))
    difference = score([0] * 200, strata, paired=True)
    assert difference["lower"] < 0 < difference["upper"]
    assert difference["decision_lower"] <= difference["lower"]
    positive = score([1] * 30 + [-1] * 10 + [0] * 160, strata, paired=True)
    assert positive["estimate"] == pytest.approx(0.1)
    assert 0 < positive["lower"] < 0.1


def test_h1_fixed_directions_and_no_vote_or_tie_credit():
    rows = [
        dict(x, setting="gemma26-off", correct=int(x["fmt"] in ("N", "NH"))) for x in _natural()
    ]
    out = summarize(rows, draws=15)
    h1 = out["settings"]["gemma26-off"]["H1"]
    assert h1["hits"] == 12 and len(h1["pairs"]) == 28
    assert h1["P"]["estimate"] == pytest.approx(0.6)
    assert h1["B12"]["estimate"] == 1 and h1["without_named"]["estimate"] == 0
    assert h1["pairs"]["N-H"]["wrong_to_right"] == 1
    assert h1["passed"] is None and out["H1_coverage"]["planned"] == 8
    rows[0]["missing"] = True
    out = summarize(rows, draws=15)["settings"]["gemma26-off"]["H1"]
    assert out["incomplete"] == 1 and out["P_range"] == pytest.approx([0.54, 0.6])
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], draws=10)


def test_natural_only_decisions_and_missing_channel():
    rows = list(_natural())
    rows[0]["truncated"] = True
    out = summarize(
        rows + [{"panel": p} for p in ("four", "six", "challenge", "external")], draws=20
    )
    json.dumps(out, allow_nan=False)
    setting = out["settings"]["gemma26-on"]
    assert set(out["replication"]) == {"H1", "H2-N", "H4"}
    assert set(setting) == {"panels", "on_rewrites", "H2-N", "H4"}
    h2, h4 = setting["H2-N"], setting["H4"]
    curve = h2["natural"]["curve"]
    assert curve[6]["G_T"]["estimate"] == 6
    assert h2["natural"]["high_minus_low"]["G_T"]["estimate"] == pytest.approx(3)
    assert not h4["complete"] and h4["passed"] is None
    assert setting["panels"]["natural"]["error"] == pytest.approx(1 / 160)
    rows[0]["T"] = None
    h2 = summarize(rows, draws=10)["settings"]["gemma26-on"]["H2-N"]
    gap = h2["natural"]["high_minus_low"]
    assert gap["G_T"]["estimate"] is None and h2["passed"] is None
    assert gap["G_O"]["estimate"] == 3
    assert gap["G_T_min"]["estimate"] < gap["G_T_max"]["estimate"]
    saved = h2["natural"]["savings"]["T"]
    assert saved["estimate"] is None and saved["unknown_pairs"] == 6
    assert saved["range"][0] < saved["range"][1]


def test_device_pair_timing_requires_same_clean_session():
    rows = [
        _row(
            "extra",
            str(i // 4),
            "base",
            str(i % 4),
            f,
            batch=1,
            first="A",
            session="x",
            device_seconds=(16 if f == "A" else 8),
        )
        for f in "AH"
        for i in range(100)
    ]
    assert _device(rows, 4000, 20)["H_over_A"]["estimate"] == 0.5
    rows[0]["session"] = "y"
    assert not _device(rows, 4000, 20)["clean_pairs"]
    rows[0]["session"] = "x"
    rows[3]["device_seconds"] = None
    assert _device(rows, 4000, 20)["H_over_A"] is None


def test_h4_uses_ratio_of_means_including_truncated_costs():
    rows = []
    for i, (a, h) in enumerate(((10, 35), (210, 55))):
        for f, price in (("A", a), ("H", h)):
            for q in range(4):
                row = _row("natural", str(i), "base", str(q), f, t=price)
                row["truncated"] = i == 0 and f == "H" and q == 0
                rows.append(row)
    out = summarize(rows, draws=50)["settings"]["gemma26-on"]["H4"]
    assert out["J_H"]["estimate"] == 0.5
    assert out["U_H_over_A"]["estimate"] == pytest.approx((35 + 55 + 102) / (10 + 210 + 102))
    assert out["costs"]["saved_output"]["estimate"] == pytest.approx(65)
    assert out["cells_HA"]["01"] == 1
    assert out["passed"] is None


def test_sparse_h1_is_review_only_even_with_positive_percentile():
    rows = [
        dict(
            x,
            block=f"{x['block']}-{i}",
            setting="granite8-off",
            correct=int(x["fmt"] in ("N", "NH") and i < 2 and x["h"] < 8),
        )
        for i in range(50)
        for x in _natural()
    ]
    h1 = summarize(rows, draws=500)["settings"]["granite8-off"]["H1"]
    assert h1["discordant_trees"] == 8 and h1["sparse_disagreement"]
    assert h1["hits"] == 12 and h1["P"]["lower"] > 0
    assert h1["passed"] is None and h1["status"] == "REVIEW"
    assert h1["percentile_passed"] is True
    assert h1["pairs"]["N-A"]["cells"]["10"] == 8
