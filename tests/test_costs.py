"""Only synthetic, aggregate training records. No model or dataset is loaded."""

import pytest

from ci_rasp.rq2 import costs
from ci_rasp.scoring import frames, learning


def test_budget_stops_at_104k():
    curve = {t: t / 128000 for t in frames()}
    y = 104000 / 128000
    assert costs.fixed_budget(curve, 24000) == pytest.approx(
        dict(joint_steps=104000, J=y, auc=y / 2)
    )
    with pytest.raises(ValueError, match="duration"):
        costs.fixed_budget(curve, 22000)
    del curve[10000]
    with pytest.raises(ValueError, match="68"):
        costs.fixed_budget(curve, 24000)


def test_b2_keeps_censor_and_prefix():
    curve = {t: 0.4 for t in frames()}
    row = costs.learning_record(curve)
    assert row["total_examples"] == row["total_restricted_examples"] == 152000 * 64
    assert row["censored"] and row["restricted_examples"] == 128000 * 64
    assert row["warm_examples_in_format"] == 8 * 24000
    assert row["joint_examples"] == 128000 * 64
    low = row["threshold35"]
    assert not low["censored"] and low["total_restricted_examples"] == 24250 * 64
    curve[126000] = curve[128000] = 0.5
    end = costs.learning_record(curve)
    assert end["restricted_examples"] == row["restricted_examples"] and not end["censored"]
    assert end["early"] == pytest.approx(
        learning({t: curve[t] for t in frames(32000)}, 32000)["auc"]
    )


def test_retention_checks_cover_all_formats_and_frames():
    rates = {k: 0.98 for k in costs.RETENTION_STEPS}
    rates["112000"] = 0.94
    assert costs.retention(rates, "N")["N"]["retained_late"] is False
    panel = {k: dict.fromkeys(costs.FORMATS, 0.95) for k in rates}
    assert costs.retention(panel, "mix")["H"]["retained_late"]
    del panel["4000"]["N"]
    with pytest.raises(ValueError, match="retention"):
        costs.retention(panel, "mix")
    del rates["8000"]
    with pytest.raises(ValueError, match="retention"):
        costs.retention(rates, "N")


@pytest.fixture
def paired_rows():
    # One weak L2 parent affects the all-depth sensitivity, but no B branch.
    mixed, single = [], []
    curve = costs.learning_record(dict.fromkeys(frames(), 0.4))
    for block in range(10):
        for depth in (2, 3, 4, 6):
            for pe in ("rope", "nope"):
                weak = (block, depth, pe) == (0, 2, "nope")
                shared = dict(
                    block=block,
                    depth=depth,
                    pe=pe,
                    parent_id=f"{block}-{depth}-{pe}",
                    stable_parent=not weak,
                    warm_examples=24000 * 64,
                    warm_tokens=2,
                    warm_padding=1,
                    warm_seconds=1,
                    joint_tokens=5,
                    joint_padding=2,
                    joint_seconds=3,
                )
                mixed.append(
                    dict(
                        **shared,
                        format="mix",
                        joint_examples=128000 * 64,
                        J=dict.fromkeys(costs.FORMATS, 0.4),
                        by_format={f: dict(gate_bind=0.87 if weak else 1) for f in costs.FORMATS},
                    )
                )
                if depth == 4 and pe == "rope":
                    for fmt in costs.FORMATS:
                        single.append(
                            dict(
                                **shared,
                                **curve,
                                format=fmt,
                                gate_status="PASS_FIXED",
                                gate_bind=1.0,
                                final_bind=1.0,
                                retention=dict.fromkeys(costs.RETENTION_STEPS, 1.0),
                                retained_late=True,
                            )
                        )
    return mixed, single


def test_only_l4_rope_shares_costs_across_arms(paired_rows):
    a, b = paired_rows
    result = costs.report(a[::-1], b, 10)
    assert len(result["parents"]) == 80
    for key, p in result["parents"].items():
        assert p["branches"] == (9 if key.endswith("-4-rope") else 1)
    assert result["costs"]["physical"]["examples"] == 1_433_600_000
    assert result["costs"]["logical"]["examples"] == 1_556_480_000
    assert result["common_pass_A"]["rope"]["n"] == 9
    assert result["common_pass_A"]["nope"]["n"] == 9
    depths = result["by_depth"]
    assert all(set(depths[d]) == {"common_pass_A"} for d in ("2", "3", "6"))
    assert depths["4"]["common_pass_B"]["n"] == 10
    assert depths["4"]["budget_128k"]["auc"]["formats"]["N"] == pytest.approx(0.4)
    lines = costs.markdown(result)
    assert "| 2 | 10/10 | 9/10 |" in lines
    assert "| 4 | 10/10 | 80 | 0 | 0/20 |" in lines


def test_reject_invalid_single_branches(paired_rows):
    a, b = paired_rows
    for change in (
        dict(depth=3),
        dict(pe="nope"),
        dict(parent_id="0-2-rope"),
        dict(warm_tokens=5),
    ):
        with pytest.raises(ValueError):
            costs.report(a, [dict(b[0], **change)] + b[1:], 10)
    for bad in (b[:-1], b + [b[0]]):
        with pytest.raises(ValueError):
            costs.report(a, bad, 10)
