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
    return _training(tmp_path, monkeypatch)


def _training(tmp_path, monkeypatch, include_c=None):
    dev, main = tmp_path / "rq2-dev", tmp_path / "rq2-main"
    wd = 0.1
    tau = 17000 if include_c is not None else None
    release = seal.release_id()
    for folder, stage in ((dev, "development"), (main, "confirmation")):
        write(folder / "identity.json", dict(stage=stage, run_id=folder.name, release=release))
    shapes = _record(dev / "banks/shapes.json", ["shape"])
    manifest = _record(dev / "banks/manifest.json", {"files": {"shapes.json": sha(shapes)}})
    fixed = {} if tau is None else dict(tau=tau, review_eligible=True)
    complete(dev, [manifest], wd=wd, **fixed)
    decision = {"wd": wd}
    if tau is not None:
        decision.update(
            tau=tau, approved=True, release=release, development_sha256=sha(dev / "complete.json")
        )
    choice = _record(tmp_path / "decision.json", decision)
    extra = {}
    if tau is not None:
        c = _record(
            tmp_path / "c-choice.json", dict(decision_sha256=sha(choice), include_c=include_c)
        )
        extra = dict(tau=tau, choice_sha256=sha(c))
    files = [_record(main / "shapes.json", read(shapes))]
    # One fixture per phase, with the actual 9/68-frame schedules.
    monkeypatch.setattr(seal, "JOBS_PER_STAGE", 1)
    monkeypatch.setattr(seal, "PARENTS", 1)
    monkeypatch.setattr(seal, "FORMATS", ("N",))
    monkeypatch.setattr(seal, "jobs", lambda *args: [next(jobs(*args))])
    stages = ["A", "B", "P", "C"] if include_c else ["A", "B"]
    for phase in stages:
        job = next(jobs(phase, wd, tau))
        if phase == "C":
            job.update(parent_id=parent_id, parent_sha256=parent_sha)
        job["signature"] = fingerprint([job, sha(manifest), release])
        files.append(_record(main / f"{phase}-jobs.json", [job]))
        root = main / "runs" / job["id"]
        _record(root / "job.json", job)
        snapshots = {}
        steps = {"A": range(0, 128001, 16000), "P": ()}.get(phase, frames())
        for name in ["stage1.pt", *(f"snapshots/{t:06d}.pt" for t in steps)]:
            source = "P" if phase == "C" and name == "stage1.pt" else phase
            weight = _record(root / name, [source, name])
            snapshots[name] = sha(weight)
            side = _record(weight.with_suffix(".sha256.json"), {"sha256": snapshots[name]})
            snapshots[str(side.relative_to(root))] = sha(side)
        stats = dict(
            job=job["id"], joint_steps=job["joint_steps"], stage1_sha256=snapshots["stage1.pt"]
        )
        if tau:
            stats.update(gate_step=2000 if phase == "A" else tau)
        if phase == "P":
            parent_id, parent_sha = job["id"], stats["stage1_sha256"]
        if phase == "C":
            stats.update(parent_sha256=parent_sha)
        done = dict(stats=stats, signature=job["signature"], snapshots=snapshots)
        files.append(_record(root / "done.json", done))
    complete(
        main,
        files,
        wd=wd,
        stages=stages,
        parent=fingerprint(read(dev / "complete.json")),
        decision_sha256=sha(choice),
        **extra,
    )
    return dev, main, decision


def test_frozen_job_count():
    for phase in ("A", "B"):
        assert len({job["id"] for job in jobs(phase, 0.1)}) == seal.JOBS_PER_STAGE == 160
    parents = {j["block"]: j for j in jobs("P", 0.1, 17000)}
    branches = list(jobs("C", 0.1, 17000))
    assert len(parents) == seal.PARENTS == 6
    assert len(branches) == 48
    for block, parent in parents.items():
        assert parent["joint_steps"] == 0 and parent["warm_steps"] == 17000
        children = [j for j in branches if j["block"] == block]
        assert {j["fmt"] for j in children} == set(seal.FORMATS)
        assert all(j["seed"] == parent["seed"] and j["warm_steps"] == 0 for j in children)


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


@pytest.mark.parametrize("include_c", [False, True])
def test_explicit_choice_and_fixed_budget(tmp_path, monkeypatch, include_c):
    dev, main, decision = _training(tmp_path, monkeypatch, include_c)
    seal.verify_training(dev, main, decision)
    receipt = read(main / "complete.json")
    write(main / "complete.json", dict(receipt, tau=18000))
    with pytest.raises(ValueError, match="development selection"):
        seal.verify_training(dev, main, decision)
    choice = tmp_path / "c-choice.json"
    for value in (not include_c, int(include_c)):
        write(choice, dict(read(choice), include_c=value))
        write(main / "complete.json", dict(receipt, choice_sha256=sha(choice)))
        with pytest.raises(ValueError, match="C choice|approved roster"):
            seal.verify_training(dev, main, decision)


@pytest.mark.parametrize("change", ["wrong_parent", "branch_copy", "provenance", "tau", "grid"])
def test_fork_rejects_inconsistent_parent_even_with_updated_receipt(tmp_path, monkeypatch, change):
    dev, main, decision = _training(tmp_path, monkeypatch, True)
    receipt = read(main / "complete.json")
    plan = main / "C-jobs.json"
    job = read(plan)[0]
    root = main / "runs" / job["id"]
    done = read(root / "done.json")
    if change == "wrong_parent":
        job["parent_id"] = "P02-L4-rope-mix"
        write(plan, [job])
        receipt["files"]["C-jobs.json"] = sha(plan)
    elif change == "branch_copy":
        # The local file, sidecar, manifest and stats agree, but differ from P.
        weight = root / "stage1.pt"
        weight.write_bytes(b"other parent")
        side = weight.with_suffix(".sha256.json")
        write(side, {"sha256": sha(weight)})
        done["snapshots"]["stage1.pt"] = done["stats"]["stage1_sha256"] = sha(weight)
        done["snapshots"][side.name] = sha(side)
    elif change == "provenance":
        done["stats"]["parent_sha256"] = "0" * 64
    elif change == "tau":
        done["stats"]["gate_step"] += 1000
    elif change == "grid":
        del done["snapshots"]["snapshots/000250.pt"]
    write(root / "done.json", done)
    receipt["files"][str((root / "done.json").relative_to(main))] = sha(root / "done.json")
    write(main / "complete.json", receipt)
    with pytest.raises(ValueError, match="signature|parent|length|schedule"):
        seal.verify_training(dev, main, decision)
