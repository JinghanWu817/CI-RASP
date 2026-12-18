"""Synthetic training receipts and byte strings only. No model or data generation."""

import json
from pathlib import Path

import pytest

from ci_rasp import seal, storage
from ci_rasp.matrix import jobs
from ci_rasp.scoring import frames
from ci_rasp.storage import fingerprint, read, sha, write
from ci_rasp.study import complete


def _record(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj))
    return path


@pytest.fixture
def training(tmp_path, monkeypatch):
    dev, main = tmp_path / "rq2-dev", tmp_path / "rq2-main"
    wd = 0.1
    release = seal.release_id()
    for folder, stage in ((dev, "development"), (main, "confirmation")):
        write(folder / "identity.json", dict(stage=stage, run_id=folder.name, release=release))
    decision = {"wd": wd}
    choice = _record(tmp_path / "decision.json", decision)
    shapes = _record(dev / "banks/shapes.json", ["shape"])
    manifest = _record(dev / "banks/manifest.json", {"files": {"shapes.json": sha(shapes)}})
    complete(dev, [manifest], wd=wd)
    files = [_record(main / "shapes.json", read(shapes))]
    # One fixture per phase, with the actual 9/68-frame schedules.
    monkeypatch.setattr(seal, "JOBS_PER_STAGE", 1)
    monkeypatch.setattr(seal, "jobs", lambda phase, wd: [next(jobs(phase, wd))])
    for phase in ("A", "B"):
        job = next(jobs(phase, wd))
        job["signature"] = fingerprint([job, sha(manifest), release])
        files.append(_record(main / f"{phase}-jobs.json", [job]))
        root = main / "runs" / job["id"]
        _record(root / "job.json", job)
        snapshots = {}
        steps = range(0, 128001, 16000) if phase == "A" else frames()
        for name in ["stage1.pt", *(f"snapshots/{t:06d}.pt" for t in steps)]:
            weight = _record(root / name, [phase, name])
            snapshots[name] = sha(weight)
            side = _record(weight.with_suffix(".sha256.json"), {"sha256": snapshots[name]})
            snapshots[str(side.relative_to(root))] = sha(side)
        stats = dict(job=job["id"], joint_steps=128000, stage1_sha256=snapshots["stage1.pt"])
        done = dict(stats=stats, signature=job["signature"], snapshots=snapshots)
        files.append(_record(root / "done.json", done))
    complete(
        main,
        files,
        wd=wd,
        stages=["A", "B"],
        parent=fingerprint(read(dev / "complete.json")),
        decision_sha256=sha(choice),
    )
    return dev, main, decision


def test_frozen_job_count():
    for phase in ("A", "B"):
        assert len({job["id"] for job in jobs(phase, 0.1)}) == seal.JOBS_PER_STAGE == 160


def test_complete_training_read_once(training, monkeypatch):
    seen = set()

    def count(path):
        if Path(path).suffix == ".pt":
            assert path not in seen
            seen.add(path)
        return sha(path)

    monkeypatch.setattr(storage, "sha", count)
    seal.verify_training(*training)
    assert len(seen) == 2 + 9 + 68


@pytest.mark.parametrize(
    "change", ["seed", "missing", "stale", "sidecar", "shape", "decision", "parent", "coverage"]
)
def test_reject_before_test_access(training, change):
    dev, main, decision = training
    receipt = read(main / "complete.json")
    plan = main / "B-jobs.json"
    job = read(plan)[0]
    root = main / "runs" / job["id"]
    done = root / "done.json"
    info = read(done)
    name = "snapshots/066000.pt"

    def replace_record(path, obj):
        write(path, obj)
        receipt["files"][str(path.relative_to(main))] = sha(path)

    if change == "seed":
        replace_record(plan, [dict(job, seed=9999)])
    elif change == "missing":
        del info["snapshots"][name]
        replace_record(done, info)
    elif change == "stale":
        (root / name).write_bytes(b"changed")
    elif change == "sidecar":
        side = (root / name).with_suffix(".sha256.json")
        write(side, {"sha256": "0" * 64})
        info["snapshots"][str(side.relative_to(root))] = sha(side)
        replace_record(done, info)
    elif change == "shape":
        replace_record(main / "shapes.json", ["different"])
    elif change == "decision":
        write(main.parent / "decision.json", {"wd": 0.3})
    elif change == "parent":
        receipt["parent"] = "0" * 64
    elif change == "coverage":
        del receipt["files"][str(done.relative_to(main))]
    write(main / "complete.json", receipt)
    with pytest.raises(ValueError):
        seal.verify_training(dev, main, decision)
