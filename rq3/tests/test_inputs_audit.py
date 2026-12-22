"""Regression cases for the real-token input audit. All data are fixtures."""

import pytest

from rq3 import token_sets as ts
from rq3.tests.test_tokens import FakeTokenizer, _cases
from rq3.appendix_panels import Audit


def _challenge_rows():
    return [
        dict(
            setting=ts.PRIMARY,
            panel="six",
            block=f"s-{r}-{p}-{side}-{i}",
            selected=True,
            fmt="A",
            kind="x",
            primary_p=p,
            chosen_side=side,
            side=side,
            r=r,
            p=p,
            eligible={"x": True},
        )
        for r in (1, 2, 3)
        for p in (1, 11)
        for side in "LR"
        for i in range(3)
    ]


def test_35_of_36_x_is_insufficient_even_if_all_r_and_positions_are_present():
    rows = _challenge_rows()
    rows[0]["eligible"]["x"] = False
    summary = ts.roster(rows, 93117)[ts.PRIMARY]["x"]
    assert summary["n"] == 35 and summary["balanced_n"] == 24 and not summary["sufficient"]
    assert sum("x" in r["balanced_rules"] for r in rows) == 24
    # Replay must be invariant to missing answers, shuffling and result scores.
    for r in rows:
        r.update(missing=True, correct=None)
    ts.verify_roster(rows[::-1], 93117)
    rows[0]["balanced_rules"].append("x")
    with pytest.raises(ValueError):
        ts.verify_roster(rows, 93117)


def test_support_is_per_model_and_input_only():
    first = _challenge_rows()
    other = [dict(r, setting=ts.REPLICA, eligible={"x": False}) for r in first]
    info = ts.roster(first + other, 92111)
    assert info[ts.PRIMARY]["x"]["sufficient"]
    assert info[ts.REPLICA]["x"]["balanced_n"] == 0
    first[0]["missing"] = True
    ts.verify_roster(first + other, 92111)


@pytest.mark.parametrize("panel", ["four", "six"])
def test_still_prefer_six_question_isolation_after_perfect_anchor_matching(panel):
    # Same template and same anchors. One balance-only source changes from two to three digits.
    tok = FakeTokenizer(gemma=True, pattern=r"v|\d| +|[a-zA-Z]+|.")
    audit = Audit({"gemma26": tok, "granite8": FakeTokenizer()})
    good = _cases(panel)
    fixed = {r["s"] for r in good if r["kind"] == "anchor"}
    idx = next(r["s"] for r in good if r["kind"] == "balance" and r["s"] not in fixed)
    names = list(good[0]["names"])
    names[idx] = "v127"
    bad = [dict(r, names=names, src=names[r["s"]], dst=names[r["t"]]) for r in good]
    ch = audit.choose(iter((bad, good)))[0]["name_choice"]
    assert ch["first"]["joint"] and ch["selected"] == 2
    assert not ch["first_diagnostics"]["six_questions"]
    assert ch["chosen_diagnostics"]["flip"] and ch["chosen_diagnostics"]["six_questions"]


def test_smoke_dispatch_is_separate_from_study_authorization(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from rq3 import __main__ as cli

    seen = []
    monkeypatch.setattr(cli, "authorize", lambda *a: pytest.fail("study access"))
    monkeypatch.setitem(sys.modules, "rq3.smoke", SimpleNamespace(run=lambda *a: seen.append(a)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["lab-rq3", "smoke", "--workdir", str(tmp_path), "--approval", str(tmp_path / "a")],
    )
    cli.main()
    assert seen == [(tmp_path, tmp_path / "a")]


def test_disabled_sliding_window_does_not_mask_real_local_attention():
    from rq3.workflow import verify_architecture

    verify_architecture(
        "glm47", dict(num_hidden_layers=47, use_sliding_window=False, sliding_window=1024)
    )
    with pytest.raises(ValueError):
        verify_architecture("glm47", dict(num_hidden_layers=47, sliding_window=1024))
    with pytest.raises(ValueError):
        verify_architecture(
            "gemma26",
            dict(
                num_hidden_layers=30,
                use_sliding_window=False,
                sliding_window=1024,
                layer_types=["sliding_attention"] * 5 + ["full_attention"],
            ),
        )


def test_offline_assignment_rebuilds_the_same_candidates():
    from rq3.appendix_panels import records, FIXTURE_SEED, reassign
    from rq3.appendix_panels import assign_records

    for name in ("four", "six"):
        cases = _cases(name)
        rows = assign_records(FIXTURE_SEED, "fixture", records(cases))
        assert reassign(rows, None) == rows


def test_adaptive_oracle_finds_two_bit_xor_only_at_depth_two():
    from rq3.probes import _best

    assert _best(["OO", "OC", "CO", "CC"], [1, 0, 0, 1], 2) == [0.5, 0.5, 1.0]


def test_late_name_candidates_align_digit_widths_without_moving_slots():
    from rq3.appendix_panels import assign_records
    from rq3.appendix_panels import records

    def inspect(candidates):
        samples = list(candidates)
        assert len(samples) == 64
        for block in samples[-8:]:
            names = {r[k] for r in block for k in ("src", "dst")}
            assert len({len(name) for name in names}) == 1
        return samples[-1]

    for panel in ("six", "four"):
        block = assign_records(9391, "fixture", records(_cases(panel)), inspect)
        assert len(set(block[0]["names"])) == len(block[0]["levels"])


def test_tier_budget_uses_balanced_accuracy():
    from rq3.probes import _best

    assert _best(["O", "O", "O", "O"], [0, 1, 1, 1], 1) == [0.5, 0.5]


def test_negative_controls_include_old_cost_contrast_and_adaptive_risk():
    from rq3.probes import check
    from rq3.appendix_panels import generate

    obs = check(generate(98162, False, set(), small=True))
    for panel in ("four", "six", "challenge"):
        assert obs["tiers"][panel]["n"] > 0
        assert 0 <= obs["adaptive_oracle"][panel]["max_bit_gap"] <= 1
        assert len(obs["adaptive_oracle"][panel]["answer"]) == 4
    assert obs["tiers"]["four"]["old_cost_contrast"] == 0
