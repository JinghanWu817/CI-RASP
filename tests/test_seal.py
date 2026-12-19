"""Synthetic manifests, not a test bank or training run."""

import hashlib
from dataclasses import asdict
from ci_rasp.rq2.worker import Settings, _identity
import pytest
from ci_rasp import matrix, seal
from ci_rasp.formats import FORMATS
from ci_rasp.storage import atomic, read, sha, write, fingerprint


def test_snapshots_and_frame_grid():
    for phase, n, k in (("P", 0, 24), ("A", 9, 65), ("B", 68, 68)):
        task = next(matrix.jobs(phase))
        assert len(list(seal.checkpoints(task))) == n
        assert len(set(seal.artifacts(task))) == 2 * (n + 1) + k


def test_seal_rejects_missing_mismatched_records(tmp_path):
    h = hashlib.sha256(b"fixture").hexdigest()
    j = next(matrix.jobs("B"))
    p = next(job for job in matrix.jobs("P") if matrix.parent_key(job) == matrix.parent_key(j))
    j.update(parent_sha256=h, parent_id=p["id"], signature=fingerprint(j))
    paths = {}
    for name in seal.artifacts(j):
        f = tmp_path / name
        if name.endswith(".sha256.json"):
            write(f, dict(sha256=h))
        else:
            atomic(f, "fixture")
        paths[name] = sha(f)
    write(tmp_path / "job.json", j)
    stats = dict(
        job=j["id"], gate_step=24000, joint_steps=128000, parent_sha256=h, stage1_sha256=h
    )
    cfg = Settings(**seal.study()["training"])
    stats["identity"] = _identity(j, cfg)
    marker = dict(id=j["id"], config=asdict(cfg), identity=stats["identity"])
    write(tmp_path / "worker.json", marker)
    done = tmp_path / "done.json"
    write(done, dict(stats=stats, signature=j["signature"], snapshots=paths))
    seal._check_job(tmp_path, j)
    write(tmp_path / "worker.json", dict(marker, config=dict(asdict(cfg), warm_peak=1e-5)))
    with pytest.raises(ValueError, match="Worker"):
        seal._check_job(tmp_path, j)
    write(tmp_path / "worker.json", marker)
    for key, bad in (("gate_step", 22000), ("parent_sha256", "a" * 64), ("joint_steps", 64000)):
        write(done, dict(stats={**stats, key: bad}, signature=j["signature"], snapshots=paths))
        with pytest.raises(ValueError):
            seal._check_job(tmp_path, j)
    write(done, dict(stats=stats, signature=j["signature"], snapshots=paths))
    file = tmp_path / "snapshots/000250.pt"
    atomic(file, "corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        seal._check_job(tmp_path, j)
    paths["snapshots/000250.pt"] = sha(file)
    write(done, dict(stats=stats, signature=j["signature"], snapshots=paths))
    with pytest.raises(ValueError, match="sidecar"):
        seal._check_job(tmp_path, j)
    paths.pop("frames/000250.json")
    write(done, dict(stats=stats, signature=j["signature"], snapshots=paths))
    with pytest.raises(ValueError, match="schedule"):
        seal._check_job(tmp_path, j)


def test_paired_fresh_predictions(tmp_path):
    start = tmp_path / "frames/000000.json"
    initial = {}
    for a in matrix.jobs("A"):
        table = {f: dict(pred_sha256=fingerprint([a["id"], f])) for f in FORMATS}
        write(start, dict(fresh=table))
        seal._verify_start(tmp_path, a, initial)
    assert len(initial) == 80
    for b in matrix.jobs("B"):
        parent = f"A{b['block'] + 1:02d}-L4-rope-mix"
        table = {f: dict(pred_sha256=fingerprint([parent, f])) for f in FORMATS}
        write(start, dict(cross_fresh=table))
        seal._verify_start(tmp_path, b, initial)
    table["MD"]["pred_sha256"] = "?" * 64
    write(start, dict(cross_fresh=table))
    with pytest.raises(ValueError, match="Missing"):
        seal._verify_start(tmp_path, b, initial)
    table["MD"]["pred_sha256"] = "a" * 64
    write(start, dict(cross_fresh=table))
    with pytest.raises(ValueError, match="Step-zero"):
        seal._verify_start(tmp_path, b, initial)
