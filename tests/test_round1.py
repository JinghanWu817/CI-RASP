"""Exercise the handoff without hardware, study banks or model updates."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ci_rasp import round1, study
from ci_rasp.cli import main
from ci_rasp.formats import FORMATS
from ci_rasp.matrix import jobs
from ci_rasp.scoring import frames
from ci_rasp.policy import ROOT, release_id, require_approval
from ci_rasp.storage import read, write


def _cmd(work):
    return ["round1", "--workdir", str(work), "--approve-development"]


def test_opt_in_and_phase_boundaries(tmp_path, monkeypatch):
    assert round1.PIN.read_text().strip() == release_id()
    for argv in (_cmd(tmp_path)[:-1], _cmd(ROOT), _cmd(Path("relative"))):
        with pytest.raises(SystemExit):
            main(argv)
    for stage in ("confirmation", "score", "rq3"):
        with pytest.raises(PermissionError):
            require_approval(None, stage)
    monkeypatch.setattr(round1, "PIN", tmp_path / "pin")
    round1.PIN.write_text("changed")
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    assert list(tmp_path.iterdir()) == [round1.PIN]


def test_offline_requires_every_test_module_and_no_skips(tmp_path):
    path = tmp_path / "report.xml"
    cases = "".join(
        f'<testcase classname="tests.{p.stem}.Example" />'
        for p in (ROOT / "tests").glob("test_*.py")
    )
    path.write_text(f"<testsuite>{cases}</testsuite>")
    assert round1._test_count(path) == cases.count("<testcase")
    for bad in ("", "<testcase/>", cases + "<testcase><skipped/></testcase>"):
        path.write_text(f"<testsuite>{bad}</testsuite>")
        with pytest.raises(RuntimeError):
            round1._test_count(path)


@pytest.fixture
def simulator(monkeypatch):
    events = []
    config = {"W": True, "V": True, "gpu": True}

    def offline(folder):
        events.append("offline")
        return dict(passed=True, python="mock", numpy="mock", torch="mock")

    def gpu(devices, folder):
        events.append("gpu")
        if not config["gpu"]:
            raise RuntimeError("private-host-path")
        return dict(
            passed=True, tf32=False, cuda="mock", devices=[dict(device=d) for d in devices]
        )

    def prepare(bankdir, phase, seed):
        assert phase == "development"
        events.append("banks")
        write(bankdir / "manifest.json", {"fixture": True})

    def fixture(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def phase(folder, bankdir, approval, devices, label, wd=None):
        events.append(label)
        assert approval["stage"] == "development" and len(devices) == 4
        assert (label, wd) in (("W", None), ("V", 0.1))
        tasks = list(jobs(label, wd))
        assert len(tasks) == (128 if label == "W" else 32)
        assert {j["seed"] for j in tasks} == (set(range(100, 104)) if label == "W" else {200, 201})
        write(folder / f"{label}-jobs.json", tasks)
        gate = (
            dict(gate_step=2000, gate_status="PASS", gate_min=0.96)
            if config["W"]
            else dict(gate_step=24000, gate_status="BELOW_GATE_24K", gate_min=0.82)
        )
        rows = []
        for job in tasks:
            root = folder / "runs" / job["id"]
            fixture(root / "job.json", job)
            active = FORMATS if job["fmt"] == "mix" else (job["fmt"],)
            rates = dict.fromkeys(active, gate["gate_min"])
            cap = job["joint_steps"]
            stats = dict(job=job["id"], joint_steps=cap, gate_rates=rates, wall_seconds=1, **gate)
            fixture(root / "done.json", {"stats": stats})
            rows.append((job, stats))
            if label == "V":
                metrics = {k: {"J": 0.5, "bind": 0.96 if config["V"] else 0.7} for k in active}
                steps = range(100000, 128001, 4000) if job["fmt"] == "mix" else frames()
                for t in steps:
                    fixture(
                        root / "frames" / f"{t:06d}.json",
                        dict(
                            step=t,
                            matched_full=t % 8000 == 0,
                            fresh=metrics,
                            matched=metrics,
                            controls={},
                        ),
                    )
        return rows

    monkeypatch.setattr(round1, "_offline", offline)
    monkeypatch.setattr(round1, "run_checks", gpu)
    monkeypatch.setattr(study, "devices", lambda n: [f"cuda:{k}" for k in range(n)])
    monkeypatch.setattr(study, "prepare", prepare)
    monkeypatch.setattr(study, "_run_phase", phase)
    return events, config


@pytest.mark.parametrize("eligible", [True, False])
def test_handoff_and_completed_rerun(simulator, tmp_path, eligible):
    events, config = simulator
    config["V"] = eligible
    main(_cmd(tmp_path))
    root = tmp_path / round1.RUN_ID
    assert read(root / "complete.json")["review_eligible"] is eligible
    assert read(root / "W-selection.json")["selected_wd"] == 0.1
    with ZipFile(next(root.glob("*.zip"))) as z:
        status = json.loads(z.read("status.json"))
        assert status["status"] == ("REVIEW" if eligible else "REVIEW_INELIGIBLE")
        assert "receipt.txt" in z.namelist()
        assert status["completed"] == {"W": 128, "V": 32}
        assert len(json.loads(z.read("V-review.json"))["jobs"]) == 32
        assert len(z.read("jobs.csv").splitlines()) == 161
    main(_cmd(tmp_path))
    assert events == ["offline", "gpu", "banks", "W", "V"]
    assert len(list(root.glob("*.zip.sha256"))) == 2
    # A damaged receipt must not be repackaged as a success.
    write(root / "controls.json", {"changed": True})
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    assert len(list(root.glob("*.zip"))) == 2


@pytest.mark.parametrize("where", ["gpu", "W"])
def test_diagnostic_stop(simulator, tmp_path, where):
    events, config = simulator
    config[where] = False
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    root = tmp_path / round1.RUN_ID
    assert events == (["offline", "gpu"] if where == "gpu" else ["offline", "gpu", "banks", "W"])
    assert not (root / "complete.json").exists()
    with ZipFile(next(root.glob("*.zip"))) as z:
        status = json.loads(z.read("status.json"))
        assert status["status"] == "STOPPED" and status["phase"] == where
        assert b"private-host-path" not in b"".join(z.read(k) for k in z.namelist())
        assert "V-review.json" not in z.namelist()
        assert ("W-selection.json" in z.namelist()) == (where == "W")


def test_interrupted_queue_reuses_identity(tmp_path, monkeypatch, simulator):
    events, _ = simulator
    run = study._run_phase

    def interrupted(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(study, "_run_phase", interrupted)
    with pytest.raises(SystemExit):
        main(_cmd(tmp_path))
    root = tmp_path / round1.RUN_ID
    before = read(root / "identity.json")
    monkeypatch.setattr(study, "_run_phase", run)
    main(_cmd(tmp_path))
    assert before == read(root / "identity.json")
    assert events == ["offline", "gpu", "banks"] * 2 + ["W", "V"]
    assert read(root / "preflight.json")["attempt"] == 2
