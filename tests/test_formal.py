"""End-to-end command tests with offline scalar and text fixtures only."""

import json
from zipfile import ZipFile

import pytest

from ci_rasp import evaluation, formal, gates, matrix, policy, round1, seal, study
from ci_rasp.cli import main
from ci_rasp.scoring import frames
from ci_rasp.storage import read, sha, write


def _cmd(root):
    return ["rq2", "--workdir", str(root), "--approve-rq2"]


def test_frozen_scope_and_no_shortcut(tmp_path, monkeypatch):
    cfg = policy.study()
    assert cfg["frozen"] and cfg["promotion"] == gates.PROMOTION
    assert cfg["formal_stages"] == ["A", "B"] and not cfg["allow_inference"]
    with pytest.raises(PermissionError):
        policy.require_approval(tmp_path / "absent", "rq3")
    opts = ["--workdir", str(tmp_path), "--approval", "absent", "--source", str(tmp_path)]
    for cmd in [
        _cmd(tmp_path)[:-1],
        ["run", "--stage", "confirmation", *opts],
        ["evaluate", *opts],
    ]:
        with pytest.raises(SystemExit):
            main(cmd)
    assert not list(tmp_path.iterdir())
    pin = tmp_path / "pin"
    pin.write_text("other version")
    monkeypatch.setattr(round1, "PIN", pin)
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    assert not (tmp_path / "rq2.json").exists()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    events = []
    options = {"reject": None}
    monkeypatch.setattr(formal, "_space", lambda root: None)
    monkeypatch.setattr(study, "devices", lambda n: list(range(n)))
    monkeypatch.setattr(evaluation, "devices", lambda n: list(range(n)))

    def preflight(folder, report, mark):
        events.append("preflight")
        report["offline"] = dict(passed=True)
        return list(range(4))

    def develop(dev, approval, gpus, mark):
        mark("W")
        events.append("W")
        write(dev / "warm.csv", {})
        if options["reject"] == "W":
            write(dev / "W-selection.json", dict(selected_wd=None))
            raise study.WarmupFailed("No candidate")
        mark("V")
        events.append("V")
        write(dev / "banks/shapes.json", ["fixture"])
        write(
            dev / "banks/manifest.json",
            dict(files={"shapes.json": sha(dev / "banks/shapes.json")}),
        )
        write(dev / "W-selection.json", dict(selected_wd=0.3))
        write(dev / "V-review.json", dict(review_eligible=True))
        write(dev / "controls.json", {})
        study.complete(
            dev,
            [
                dev / k
                for k in (
                    "W-selection.json",
                    "V-review.json",
                    "warm.csv",
                    "controls.json",
                    "banks/manifest.json",
                )
            ],
            review_eligible=True,
            wd=0.3,
        )

    def decision(dev):
        stable = options["reject"] != "drift"
        return dict(
            approved=stable,
            wd=0.3,
            checks=dict(stable=stable),
            reasons=[] if stable else ["stable"],
            development_sha256=sha(dev / "complete.json"),
        )

    # One mock job per formal phase. Keep the real matrix signatures, worker
    # receipts, full 9 and 68 snapshot schedules, release checks and archive.
    def assignment(phase, wd):
        return [next(matrix.jobs(phase, wd))]

    def train(fn, tasks, gpus, folder, bank):
        (job,) = tasks
        events.append(job["phase"])
        assert job["wd"] == 0.3 and job["phase"] in ("A", "B")
        assert not (tmp_path / ".rq2-score.approval.json").exists()
        out = folder / "runs" / job["id"]
        write(out / "job.json", job)
        weights = {}
        steps = frames() if job["phase"] == "B" else range(0, 128001, 16000)
        for name in ["stage1.pt", *(f"snapshots/{t:06d}.pt" for t in steps)]:
            if (
                options["reject"] == "snapshot"
                and job["phase"] == "B"
                and name == "snapshots/066000.pt"
            ):
                continue
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("mock")
            weights[name] = sha(path)
            side = path.with_suffix(".sha256.json")
            side.write_text(json.dumps({"sha256": weights[name]}))
            weights[str(side.relative_to(out))] = sha(side)
        stats = dict(
            job=job["id"],
            joint_steps=128000,
            gate_step=2000,
            gate_status="PASS",
            gate_rates={"N": 1},
            gate_min=1,
            wall_seconds=0,
            stage1_sha256=weights["stage1.pt"],
        )
        write(out / "frames/128000.json", {"controls": {}})
        write(out / "done.json", dict(stats=stats, signature=job["signature"], snapshots=weights))

    def bank(folder, stage, seed, prior):
        assert stage == "score" and prior == {"fixture"}
        assert read(tmp_path / "rq2-main/complete.json")["stages"] == ["A", "B"]
        assert (tmp_path / ".rq2-score.approval.json").is_file()
        events.append("test")
        write(folder / "manifest.json", {})
        write(folder / "shapes.json", ["fixture-test"])
        return {"test": []}

    def score(fn, jobs, devices, src, folder, seed):
        events.append("score")
        for job in jobs:
            steps = frames() if job["phase"] == "B" else range(0, 128001, 16000)
            for t in steps:
                p = folder / "scores" / job["id"] / f"{t:06d}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}")
                p.with_suffix(".digest").write_text(sha(p))

    def summary(folder, jobs, data):
        files = [
            folder / "summary" / n
            for n in ("primary.json", "secondary.json", "README.md", "curves.csv")
        ]
        for path in files:
            write(path, {})
        return files

    monkeypatch.setattr(round1, "preflight", preflight)
    monkeypatch.setattr(study, "_development", develop)
    monkeypatch.setattr(gates, "decide", decision)
    monkeypatch.setattr(study, "jobs", assignment)
    monkeypatch.setattr(seal, "jobs", assignment)
    monkeypatch.setattr(seal, "JOBS_PER_STAGE", 1)
    monkeypatch.setattr(study, "dispatch", train)
    monkeypatch.setattr(evaluation, "specs", lambda phase: assignment(phase, 0.3))
    monkeypatch.setattr(evaluation, "prepare", bank)
    monkeypatch.setattr(evaluation, "dispatch", score)
    monkeypatch.setattr(evaluation, "summarize", summary)
    return events, options


def test_formal_release_recovery_and_repackage(lab, tmp_path):
    events, _ = lab
    main(_cmd(tmp_path))
    assert events == ["preflight", "W", "V", "A", "B", "test", "score"]
    with ZipFile(tmp_path / read(tmp_path / "progress.json")["archive"]) as z:
        assert json.loads(z.read("status.json"))["status"] == "COMPLETE"
        assert "summary/primary.json" in z.namelist()
    events.clear()
    main(_cmd(tmp_path))
    assert not events
    main(["status", str(tmp_path)])


@pytest.mark.parametrize("failure", ["W", "drift"])
def test_scientific_stop_is_terminal(lab, tmp_path, failure):
    events, options = lab
    options["reject"] = failure
    main(_cmd(tmp_path))
    assert events == (["preflight", "W"] if failure == "W" else ["preflight", "W", "V"])
    assert read(tmp_path / "progress.json")["outcome"] == "REVIEW"
    assert not read(tmp_path / "decision.json")["approved"]
    assert not (tmp_path / "rq2-main").exists() and not (tmp_path / "rq2-score").exists()
    events.clear()
    main(_cmd(tmp_path))
    assert not events


def test_missing_checkpoint_stops_before_scoring(lab, tmp_path):
    events, options = lab
    options["reject"] = "snapshot"
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    assert events == ["preflight", "W", "V", "A", "B"]
    assert read(tmp_path / "progress.json")["outcome"] == "STOPPED"
    assert not (tmp_path / ".rq2-score.approval.json").exists()
    assert not (tmp_path / "rq2-score").exists()


def test_score_interruption_leaves_training_completed(lab, tmp_path, monkeypatch):
    events, _ = lab
    with monkeypatch.context() as scoped:
        scoped.setattr(
            evaluation,
            "dispatch",
            lambda *args: (_ for _ in ()).throw(RuntimeError("interrupted")),
        )
        with pytest.raises(SystemExit):
            main(_cmd(tmp_path))
    assert read(tmp_path / "progress.json")["outcome"] == "STOPPED"
    events.clear()
    main(_cmd(tmp_path))
    assert events == ["preflight", "test", "score"]
    assert read(tmp_path / "progress.json")["outcome"] == "COMPLETE"
