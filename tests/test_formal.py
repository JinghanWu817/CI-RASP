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


def test_frozen_scope_and_no_shortcut(tmp_path, monkeypatch, simulated_release):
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
def lab(tmp_path, monkeypatch, simulated_release):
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
        write(dev / "W-selection.json", dict(selected_wd=0.3, wd=0.3, tau=5000, c_parent={}))
        write(dev / "V-warm.json", dict(wd=0.3, tau=5000, c_parent={}))
        write(dev / "V-review.json", dict(review_eligible=True))
        write(dev / "controls.json", {})
        study.complete(
            dev,
            [
                dev / k
                for k in (
                    "W-selection.json",
                    "V-review.json",
                    "V-warm.json",
                    "warm.csv",
                    "controls.json",
                    "banks/manifest.json",
                )
            ],
            review_eligible=options["reject"] != "drift",
            wd=0.3,
            tau=5000,
        )

    def decision(dev):
        stable = options["reject"] != "drift"
        return dict(
            approved=stable,
            c_parent={"W": {}, "V": {}},
            wd=0.3,
            tau=5000,
            checks=dict(stable=stable),
            reasons=[] if stable else ["stable"],
            development_sha256=sha(dev / "complete.json"),
        )

    # One mock job per formal phase. Keep the real matrix signatures, worker
    # receipts, full 9 and 68 snapshot schedules, release checks and archive.
    def assignment(phase, wd, tau=None):
        return [next(matrix.jobs(phase, wd, tau))]

    def train(fn, tasks, gpus, folder, bank, warm_only=False):
        (job,) = tasks
        events.append(job["phase"])
        assert job["wd"] == 0.3 and job["phase"] in ("A", "B", "P", "C")
        assert not (tmp_path / ".rq2-score.approval.json").exists()
        out = folder / "runs" / job["id"]
        write(out / "job.json", job)
        weights = {}
        steps = (
            ()
            if job["phase"] == "P"
            else frames() if job["phase"] in ("B", "C") else range(0, 128001, 16000)
        )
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
            joint_steps=job["joint_steps"],
            parent_sha256=job.get("parent_sha256"),
            gate_step=5000,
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
        actual = read(tmp_path / "rq2-main/complete.json")["stages"]
        assert actual == (["A", "B", "P", "C"] if options.get("include") else ["A", "B"])
        assert (tmp_path / ".rq2-score.approval.json").is_file()
        events.append("test")
        write(folder / "manifest.json", {})
        write(folder / "shapes.json", ["fixture-test"])
        return {"test": []}

    def score(fn, jobs, devices, src, folder, seed):
        events.append("score")
        for job in jobs:
            steps = (
                ()
                if job["phase"] == "P"
                else frames() if job["phase"] in ("B", "C") else range(0, 128001, 16000)
            )
            for t in steps:
                p = folder / "scores" / job["id"] / f"{t:06d}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("{}")
                p.with_suffix(".digest").write_text(sha(p))

    def summary(folder, jobs, data, *, training):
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
    monkeypatch.setattr(seal, "PARENTS", 1)
    monkeypatch.setattr(seal, "FORMATS", ("N",))
    monkeypatch.setattr(study, "dispatch", train)
    monkeypatch.setattr(evaluation, "specs", lambda phase, tau=None: assignment(phase, 0.3, tau))
    monkeypatch.setattr(evaluation, "prepare", bank)
    monkeypatch.setattr(evaluation, "dispatch", score)
    monkeypatch.setattr(evaluation, "summarize", summary)
    return events, options


def test_formal_release_recovery_and_repackage(lab, tmp_path):
    events, _ = lab
    main(_cmd(tmp_path))
    assert events == ["preflight", "W", "V"]
    assert read(tmp_path / "progress.json")["phase"] == "C-review"
    assert not (tmp_path / "rq2-main").exists()
    main(_cmd(tmp_path))
    assert events == ["preflight", "W", "V"]
    main(_cmd(tmp_path) + ["--c-decision", "omit"])
    assert events == ["preflight", "W", "V", "preflight", "A", "B", "test", "score"]
    assert read(tmp_path / "c-choice.json")["include_c"] is False
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path) + ["--c-decision", "include"])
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
    main(_cmd(tmp_path))
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path) + ["--c-decision", "omit"])
    assert events == ["preflight", "W", "V", "preflight", "A", "B"]
    assert read(tmp_path / "progress.json")["outcome"] == "STOPPED"
    assert not (tmp_path / ".rq2-score.approval.json").exists()
    assert not (tmp_path / "rq2-score").exists()


def test_score_interruption_leaves_training_completed(lab, tmp_path, monkeypatch):
    events, _ = lab
    main(_cmd(tmp_path))
    with monkeypatch.context() as scoped:
        scoped.setattr(
            evaluation,
            "dispatch",
            lambda *args: (_ for _ in ()).throw(RuntimeError("interrupted")),
        )
        with pytest.raises(SystemExit):
            main(_cmd(tmp_path) + ["--c-decision", "omit"])
    assert read(tmp_path / "progress.json")["outcome"] == "STOPPED"
    events.clear()
    main(_cmd(tmp_path))
    assert events == ["preflight", "test", "score"]
    assert read(tmp_path / "progress.json")["outcome"] == "COMPLETE"


def test_checkout_release_status(tmp_path):
    cfg = policy.study()
    if cfg["frozen"]:
        round1._check_release(policy.release_id())
        assert cfg["status"] == "rq2-frozen"
    else:
        assert cfg["status"] == "rq2-abc-draft"
        assert not any(v for k, v in cfg.items() if k.startswith("allow_"))
        for cmd in (
            _cmd(tmp_path),
            ["round1", "--workdir", str(tmp_path), "--approve-development"],
        ):
            with pytest.raises(SystemExit):
                main(cmd)
        assert not list(tmp_path.iterdir())


def test_cannot_pick_c_before_review(lab, tmp_path):
    events, _ = lab
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path) + ["--c-decision", "include"])
    assert events == [] and not (tmp_path / "c-choice.json").exists()


def test_review_with_shared_parent_and_branch(lab, tmp_path):
    events, options = lab
    options["include"] = True
    main(_cmd(tmp_path))
    main(_cmd(tmp_path) + ["--c-decision", "include"])
    assert events == ["preflight", "W", "V", "preflight", "A", "B", "P", "C", "test", "score"]
    job = read(tmp_path / "rq2-main/C-jobs.json")[0]
    assert job["parent_id"] == "P01-L4-rope-mix"
    assert job["parent_sha256"] == sha(tmp_path / "rq2-main/runs" / job["parent_id"] / "stage1.pt")
    assert not (tmp_path / "rq2-score/scores" / job["parent_id"]).exists()
    assert read(tmp_path / "progress.json")["outcome"] == "COMPLETE"


def test_development_scope_stops_and_reuses_verified_receipt(lab, tmp_path):
    events, options = lab
    dev = ["rq2", "--workdir", str(tmp_path), "--approve-development"]
    for invalid in (["--approve-rq2"], ["--c-decision", "include"], ["--c-decision", "omit"]):
        with pytest.raises(SystemExit):
            main(dev + invalid)
    assert not events and not list(tmp_path.iterdir())
    main(dev)
    assert events == ["preflight", "W", "V"]
    assert read(tmp_path / "progress.json")["phase"] == "C-review"
    assert read(tmp_path / "rq2.json")["stages"] == ["W", "V", "VP", "C-review"]
    assert not any(
        (tmp_path / p).exists()
        for p in (
            "rq2-main",
            "rq2-score",
            "c-choice.json",
            ".rq2-main.approval.json",
            ".rq2-score.approval.json",
        )
    )
    digest = sha(tmp_path / "rq2-dev/complete.json")
    events.clear()
    main(dev)
    assert events == []
    main(_cmd(tmp_path) + ["--c-decision", "omit"])
    assert events == ["preflight", "A", "B", "test", "score"]
    assert digest == sha(tmp_path / "rq2-dev/complete.json")
    with pytest.raises(SystemExit):
        main(dev)
    assert events == ["preflight", "A", "B", "test", "score"]


def test_development_scope_rejects_saved_choice(lab, tmp_path):
    events, _ = lab
    dev = ["rq2", "--workdir", str(tmp_path), "--approve-development"]
    main(dev)
    events.clear()
    write(
        tmp_path / "c-choice.json",
        dict(decision_sha256=sha(tmp_path / "decision.json"), include_c=False),
    )
    with pytest.raises(SystemExit):
        main(dev)
    assert not events and not (tmp_path / "rq2-main").exists()
