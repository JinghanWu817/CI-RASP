"""No GPU, optimizer, generated panels or model weights. Simulate the full job topology."""

from collections import Counter
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile
import pytest

from ci_rasp import evaluation, formal, matrix, policy, round1, seal, study
from ci_rasp.cli import main
from ci_rasp.formal_report import SCORES
from ci_rasp.rq2 import diagnostics
from ci_rasp.storage import fingerprint, read, sha, write, atomic


def command(root):
    return ["rq2", "--workdir", str(root), "--approve-rq2"]


def test_review_has_no_launch_side_effects(tmp_path, monkeypatch):
    cfg = policy.study()
    monkeypatch.setattr(policy, "study", lambda: dict(cfg, frozen=False))
    monkeypatch.setattr(round1, "study", policy.study)
    with pytest.raises(SystemExit):
        main(command(tmp_path))
    assert not list(tmp_path.iterdir())
    for tail in ([], ["--approve-development"], ["--c-decision", "include"]):
        with pytest.raises(SystemExit):
            main(command(tmp_path)[:-1] + tail)
    assert not list(tmp_path.iterdir())


def test_scope_and_release_interlocks(tmp_path, simulated_release):
    root = tmp_path / "workspace"
    with pytest.raises(PermissionError):
        formal.launch(SimpleNamespace(workdir=root, approve_rq2=False))
    round1.PIN.write_text("other")
    with pytest.raises(SystemExit):
        main(command(root))
    assert not root.exists()


@pytest.fixture
def lab(tmp_path, monkeypatch, simulated_release):
    # Use real controller dispatch boundaries and receipts. Replace the hardware, numeric
    # computation and large files with distinct tiny identities for each of all 240 jobs.
    events = []
    opts = {"gpu": True, "model": "RTX A6000", "fail_score": False, "bad": False}

    def offline(root):
        events.append("offline")
        return dict(passed=True, python="sim", numpy="sim", torch="sim")

    def gpu(gpus, folder):
        events.append("gpu")
        return dict(
            passed=opts["gpu"],
            model=opts["model"],
            compute_capability="8.6",
            tf32=False,
            cuda="sim",
            driver="sim",
            devices=[dict(device=d) for d in gpus],
        )

    def banks(folder, stage, seed):
        assert stage == "development"
        events.append("banks")
        cfg = policy.study()["data"]
        counts = {n: cfg[n] for n in ("train", "dev", "fresh", "dev4")}
        counts["alternate"] = counts["train"]
        files = {"shapes.json": []}
        files.update({name + ".jsonl": [] for name in counts})
        for name, value in files.items():
            write(folder / name, value)
        write(
            folder / "manifest.json",
            dict(
                identity=fingerprint([stage, seed, cfg, []]),
                counts=counts,
                files={k: sha(folder / k) for k in files},
            ),
        )
        return {}

    def dispatch(fn, tasks, gpus, folder, bank):
        events.append(("dispatch", len(tasks)))
        for j in tasks:
            out = folder / "runs" / j["id"]
            write(out / "job.json", j)
            digest = fingerprint(j["id"])
            stats = dict(
                job=j["id"],
                gate_step=24000,
                joint_steps=j["joint_steps"],
                wall_seconds=1,
                peak_mib=1,
            )
            if j["phase"] == "P":
                atomic(out / "stage1.pt", j["id"])
                assert digest != sha(out / "stage1.pt")
                digest = sha(out / "stage1.pt")
            else:
                digest = j["parent_sha256"]
                assert digest == sha(folder / "runs" / j["parent_id"] / "stage1.pt")
                stats["parent_sha256"] = digest
            write(
                out / "done.json",
                dict(
                    signature=j["signature"],
                    stats=dict(stats, stage1_sha256=digest),
                    snapshots={"stage1.pt": digest},
                ),
            )

    def summarize(folder, tasks):
        assert Counter(j["phase"] for j in tasks) == matrix.COUNTS
        for n in diagnostics.TABLES:
            atomic(folder / n, "aggregates")
        if opts["bad"]:
            name = folder / "B-jobs.json"
            grid = read(name)
            grid[-1]["depth"] = 3
            write(name, grid)
        return [folder / n for n in diagnostics.TABLES]

    def score(args, verified_digest):
        events.append("score")
        assert events.count("verified") >= 240
        approval, out = study.start(args, "score")
        assert verified_digest == approval["upstream"] == sha(args.source / "complete.json")
        if opts["fail_score"]:
            raise RuntimeError("private test path")
        for name in SCORES:
            atomic(out / name, "mock summary")
        study.complete(
            out,
            [out / name for name in SCORES],
            parent=fingerprint(read(args.source / "complete.json")),
        )

    monkeypatch.setattr(formal, "_space", lambda p: None)
    monkeypatch.setattr(round1, "_offline", offline)
    monkeypatch.setattr(round1, "run_checks", gpu)
    monkeypatch.setattr(study, "devices", lambda n: [f"cuda:{i}" for i in range(n)])
    monkeypatch.setattr(study, "prepare", banks)
    monkeypatch.setattr(study, "split", lambda data: ({}, {}))
    monkeypatch.setattr(study, "dispatch", dispatch)
    monkeypatch.setattr(diagnostics, "summarize_training", summarize)
    monkeypatch.setattr(seal, "_check_job", lambda *args: events.append("verified"))
    monkeypatch.setattr(seal, "_verify_start", lambda *args: None)
    monkeypatch.setattr(evaluation, "run", score)
    return tmp_path / "run", events, opts


def test_full_run_and_repackage(lab):
    root, events, opts = lab
    main(command(root))
    assert events[:5] == ["offline", "gpu", "banks", ("dispatch", 80), ("dispatch", 160)]
    assert events[-1] == "score"
    assert events.count("verified") == 240
    p = read(root / "progress.json")
    assert p["outcome"] == "COMPLETE"
    path = root / p["archive"]
    assert path.with_suffix(".zip.sha256").read_text().split()[0] == sha(path)
    with ZipFile(path) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split()
            assert digest == sha256(z.read(name)).hexdigest()
        assert set(SCORES).issubset(z.namelist())
        assert z.read("summary.md").count(b"80/80") == 3
        assert not any(n.endswith((".pt", ".jsonl")) for n in z.namelist())
    events.clear()
    main(command(root))
    assert not events
    assert len(list(root.glob("*COMPLETE*.zip"))) == 2
    atomic(root / "rq2-score/summary/README.md", "corrupt")
    with pytest.raises(SystemExit):
        main(command(root))
    assert read(root / "progress.json")["outcome"] == "STOPPED"


def test_failed_gpu_prevents_banks(lab):
    root, events, opts = lab
    opts["gpu"] = False
    with pytest.raises(SystemExit):
        main(command(root))
    assert events == ["offline", "gpu"]
    assert not (root / "rq2-main").exists()


def test_tamper_stops_before_score(lab):
    root, events, opts = lab
    opts["bad"] = True
    with pytest.raises(SystemExit):
        main(command(root))
    assert "score" not in events
    assert not (root / ".rq2-score.approval.json").exists()
    assert not (root / "rq2-score").exists()


def test_score_resume_and_gpu_lock(lab):
    root, events, opts = lab
    opts["fail_score"] = True
    with pytest.raises(SystemExit):
        main(command(root))
    assert (root / "rq2-main/complete.json").exists()
    opts.update(fail_score=False, model="RTX 6000 Ada")
    with pytest.raises(SystemExit):
        main(command(root))
    assert events.count("score") == 1
    opts["model"] = "RTX A6000"
    main(command(root))
    assert events.count("banks") == 1 and events.count("score") == 2
    assert read(root / "progress.json")["outcome"] == "COMPLETE"


def test_workdir_probe_rejects_unsupported_archive_filesystem(tmp_path, monkeypatch):
    monkeypatch.setattr(formal.shutil, "disk_usage", lambda p: SimpleNamespace(free=321 * 2**30))
    formal._space(tmp_path)
    assert not list(tmp_path.iterdir())

    def no_links(*args):
        raise OSError("unsupported")

    monkeypatch.setattr(formal.os, "link", no_links)
    with pytest.raises(RuntimeError, match="hard links"):
        formal._space(tmp_path)
    assert not list(tmp_path.iterdir())


def test_uptime_at_interruption_and_resume(lab, monkeypatch):
    root, events, opts = lab
    t = [10]
    monkeypatch.setattr(formal, "monotonic", lambda: t[0])
    score = evaluation.run

    def slow(*args, **kwargs):
        t[0] += 120
        return score(*args, **kwargs)

    monkeypatch.setattr(evaluation, "run", slow)
    opts["fail_score"] = True
    with pytest.raises(SystemExit):
        main(command(root))
    assert read(root / "progress.json")["wall_seconds"] == 120
    t[0] += 3600  # The wait for a second allocation is not part of controller uptime.
    opts["fail_score"] = False
    main(command(root))
    assert read(root / "progress.json")["wall_seconds"] == 240
    assert read(root / "preflight.json")["wall_seconds"] == 240


def test_timer_stops_before_publication():
    from threading import Event

    ready = Event()
    ticks = []

    def persist():
        ticks.append(1)
        ready.set()

    with formal._heartbeat(persist, interval=0.01):
        assert ready.wait(5)
    assert ticks
