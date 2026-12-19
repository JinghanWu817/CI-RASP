"""Exercise the timing and paired rewrite summaries without study inputs."""

import json

import pytest

from ci_rasp.formats import FORMATS
from ci_rasp.rq2 import diagnostics as diag
from ci_rasp.storage import write


def test_status_only_extrapolates_measured_cells(tmp_path, monkeypatch):
    jobs = [
        dict(id=f"P{i}", depth=d, pe="rope", fmt="mix", warm_steps=24000, joint_steps=0)
        for i, d in enumerate([2, 6])
    ]
    monkeypatch.setattr(diag, "jobs", lambda phase: jobs if phase == "P" else [])
    base = tmp_path / "runs"
    assert diag.estimate(tmp_path)["training_hours_left"] is None
    path = base / "P0"
    write(path / "resume.json", dict(step=16000))
    (path / "train.jsonl").write_text(
        "\n".join(
            json.dumps(dict(step=t, seconds=s, event="gate"))
            for t, s in [(8000, 400), (16000, 799), (16000, 800)]
        )
        + "\n{"
    )
    assert diag._intervals(path) == [50.0]
    assert diag.estimate(tmp_path)["untimed_pending_cells"] == 1
    write(base / "P1" / "done.json", {})
    assert diag.estimate(tmp_path)["training_hours_left"] == round(400 / 3600, 2)


def test_cross_fresh_distinguishes_training_from_reading():
    cross = {
        (9, 4, 8000, f, g): 0.6 + 0.05 * (f == "N") + 0.10 * (g == "N") + 0.2 * (f == g == "N")
        for f in FORMATS
        for g in FORMATS
    }
    result = list(diag._contrasts(cross))
    assert len(result) == 4
    assert {(r["seed"], r["depth"]) for r in result} == {(9, 4)}
    first = result[0]
    assert (first["f"], first["g"]) == ("N", "H")
    assert first["training"] == pytest.approx(0.15)
    assert first["reading"] == pytest.approx(0.20)
    assert first["specialization"] == pytest.approx(0.20)
    assert result[-1]["training"] == 0


def test_summary_uses_measured_late_windows(tmp_path, monkeypatch):
    def read(path):
        t = int(path.stem)
        data = {f: dict(J=(0.1 + t / 200000 if f == "H" else 0.1)) for f in FORMATS}
        return dict(step=t, matched=data, dev4=data, dv=data, fresh=data, controls={})

    monkeypatch.setattr(diag, "read", read)
    trends = {r["format"]: r for r in diag._joint(tmp_path, dict(phase="A", id="A"), [], {}, {})}
    assert trends["H"]["direction"] == "rising"
    assert trends["H"]["slope_per_1k"] == pytest.approx(0.005)
    assert trends["mix"]["slope_per_1k"] == pytest.approx(0.005 / 8)
    assert trends["A"]["direction"] == "flat"
    assert trends["A"]["late"] == pytest.approx(0.1)


def test_training_reversals_do_not_assume_fixed_slots():
    from types import SimpleNamespace
    from ci_rasp.rq2.controls import direction_controls

    row = SimpleNamespace(
        kind="direction",
        s=(7, 9, 0, 4, 11, 20, 22, 32),
        t=(4, 0, 9, 7, 3, 4, 19, 17),
        y=(1, 1, 0, 0, 0, 1, 1, 0),
    )
    pred = list(row.y)
    pred[3] = 1
    rates = direction_controls([row], [pred])
    assert rates["root_both"] == dict(n=1, rate=1)
    assert rates["nonroot_both"]["rate"] == 0
    assert rates["nonroot_negative"]["rate"] == 0
    assert rates["nonroot_positive"]["rate"] == 1
    with pytest.raises(ValueError, match="Missing"):
        direction_controls([], [])
