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
