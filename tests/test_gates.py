"""Synthetic W/V records only. No dataset, parameters or training are used."""

import pytest

from ci_rasp import gates, study
from ci_rasp.scoring import FORMATS, frames
from ci_rasp.storage import read, sha, write


def test_coverage_and_stability_are_separate():
    rows = [
        dict(cell=i % 16, gate=i >= 2, retained=i < 30, within_two_pp=i >= 4) for i in range(32)
    ]
    checks, counts = gates._checks(rows)
    assert all(checks.values())
    assert counts == dict(gate=30, gate_cells=16, retained=30, retained_cells=16, stable=28)
    rows[4]["within_two_pp"] = False
    assert gates._checks(rows)[0] == dict(gate=True, retained=True, stable=False)
    rows[1]["gate"] = True
    rows[16]["gate"] = False
    assert not gates._checks(rows)[0]["gate"]  # 30 passes in 15 cells
    rows[0]["retained"] = False
    assert not gates._checks(rows)[0]["retained"]


@pytest.mark.parametrize("fmt", ["mix", "N"])
def test_absolute_drift_and_full_retention(fmt):
    active = set(FORMATS) if fmt == "mix" else {fmt}
    job = dict(id="V01-example", fmt=fmt, joint_steps=128000)
    sizes = dict(dev=2000, fresh=320, dev4=320)
    change = -0.02

    def frame(kind, t):
        full = t % 8000 == 0
        fresh = 0.5 + (change if t > 112000 else 0)
        return dict(
            matched_full=full,
            dev4=dict.fromkeys(active, dict(views=320, J=0.0)),
            matched=dict.fromkeys(
                active, dict(views=2000 if full else 160, bind=0.94 if t == 112000 else 1.0)
            ),
            fresh=dict.fromkeys(active, dict(views=320, J=fresh)),
        )

    def result():
        return gates._v_row(job, "PASS", frame, active, sizes)

    row = result()
    assert row["within_two_pp"] and not row["retained"]
    for change in (-0.0201, 0.0201):
        assert not result()["within_two_pp"]
    with pytest.raises(ValueError, match="panel size"):
        gates._v_row(job, "PASS", frame, active, dict(sizes, fresh=321))


def _development(dev, monkeypatch, **options):
    from abc_fixtures import simulate

    events = []
    release = gates.release_id()
    write(dev / "identity.json", dict(stage="development", release=release))
    simulate(monkeypatch, events, options)
    study._development(dev, {"release": release}, [], lambda _: None)
    return events


def test_v_first_gate_stops_before_joint(tmp_path, monkeypatch):
    events = _development(tmp_path, monkeypatch, floor=7359)
    assert events == ["banks", "W", "V-warm", "VP"]
    result = gates.decide(tmp_path)
    assert not result["approved"] and result["reasons"] == ["b_floor"]
    assert result["counts"]["b_pass"] == 15 and result["counts"]["b_cells"] == 8
    assert not list(tmp_path.glob("runs/V0*/frames/*"))


def test_verified_decision(tmp_path, monkeypatch):
    _development(tmp_path, monkeypatch, parent=7199)
    result = gates.decide(tmp_path)
    assert result["approved"] and result["wd"] == 0.1 and result["reasons"] == []
    assert result["tau"] == 3000 and result["c_parent"]["below_90"] == ["MD"]
    diagnostics = read(tmp_path / "V-review.json")["jobs"][0]
    assert (
        len(diagnostics["binding"]) == 8 and diagnostics["early_binding"]["N"]["minimum"] == 0.95
    )
    assert result["counts"]["w_pass"] == 64 and result["counts"]["stable"] == 32
    assert result["development_sha256"] == sha(tmp_path / "complete.json")
    receipt = read(tmp_path / "complete.json")
    # A new aggregate hash alone cannot override the frame-level evidence.
    report = read(tmp_path / "V-review.json")
    report["jobs"][0]["retained"] = False
    write(tmp_path / "V-review.json", report)
    receipt["files"]["V-review.json"] = sha(tmp_path / "V-review.json")
    write(tmp_path / "complete.json", receipt)
    with pytest.raises(ValueError, match="V review"):
        gates.decide(tmp_path)
    key = next(k for k in receipt["files"] if "/gates/" in k)
    del receipt["files"][key]
    write(tmp_path / "complete.json", receipt)
    with pytest.raises(ValueError, match="unverified"):
        gates.decide(tmp_path)
