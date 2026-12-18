"""Synthetic W/V records only. No dataset, parameters or training are used."""

import json

import pytest

from ci_rasp import gates, study
from ci_rasp.matrix import jobs
from ci_rasp.scoring import FORMATS, frames
from ci_rasp.storage import fingerprint, read, sha, write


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


def _development(dev):
    """Create the actual jobs and receipts with synthetic scalar measurements."""
    release = gates.release_id()
    write(dev / "identity.json", dict(stage="development", release=release))
    files = []

    def emit(key, obj):
        path = dev / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj, sort_keys=True))
        files.append(path)
        return sha(path)

    bank = emit("banks/manifest.json", {})
    emit("warm.csv", "")
    emit("controls.json", {})
    emit("W-selection.json", {"selected_wd": 0.1})
    rows = []
    for phase, wd in (("W", None), ("V", 0.1)):
        tasks = list(jobs(phase, wd))
        for job in tasks:
            job["signature"] = fingerprint([job, bank, release])
            raw = {}
            name = job["id"]
            run = f"runs/{name}/"
            active = FORMATS if job["fmt"] == "mix" else (job["fmt"],)
            rates = dict.fromkeys(active, 0.95)
            summary = dict(
                job=name,
                joint_steps=job["joint_steps"],
                gate_step=2000,
                gate_status="PASS",
                gate_min=0.95,
                gate_rates=rates,
            )
            for t in (1000, 2000):
                key = f"gates/{t:06d}.json"
                raw[key] = emit(
                    run + key,
                    dict(
                        step=t,
                        minimum=0.95,
                        streak=t // 1000,
                        passed=t == 2000,
                        formats=dict.fromkeys(active, dict(bind=0.95, views=2000)),
                    ),
                )
            if phase == "V":
                rows.append((job, summary))
                for t in range(0, 128001, 2000) if job["fmt"] == "mix" else frames():
                    full = t % 8000 == 0
                    key = f"frames/{t:06d}.json"
                    # All J values are zero. No representation advantage is required.
                    panel = dict.fromkeys(active, dict(views=320, J=0.0))
                    raw[key] = emit(
                        run + key,
                        dict(
                            step=t,
                            matched_full=full,
                            dev4=panel,
                            fresh=panel,
                            matched=dict.fromkeys(
                                active, dict(views=2000 if full else 160, bind=1.0)
                            ),
                        ),
                    )
            emit(run + "done.json", dict(signature=job["signature"], stats=summary, snapshots=raw))
        emit(phase + "-jobs.json", tasks)
    emit("V-review.json", study._review_v(dev, rows))
    study.complete(dev, files, review_eligible=True, wd=0.1)


def test_verified_decision(tmp_path):
    _development(tmp_path)
    result = gates.decide(tmp_path)
    assert result["approved"] and result["wd"] == 0.1 and result["reasons"] == []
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
