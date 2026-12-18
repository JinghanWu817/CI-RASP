"""Archive checks using only synthetic receipts and text files."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from ci_rasp.formal_report import SCORES, package_formal
from ci_rasp.matrix import specs
from ci_rasp.policy import release_id
from ci_rasp.storage import fingerprint, read, sha, write
from ci_rasp.study import complete


def _fixture(root, approved=True):
    dev, main, score = (root / d for d in ("rq2-dev", "rq2-main", "rq2-score"))
    release = release_id()

    def finish(folder, stage, names, **details):
        write(
            folder / "identity.json",
            dict(run_id=folder.name, release=release, stage=stage, approval="private"),
        )
        files = []
        for name in names:
            write(folder / name, {"row": 1})
            files.append(folder / name)
        hidden = folder / "private.json"
        write(hidden, {"private": "private"})
        complete(folder, files + [hidden], **details)
        return fingerprint(read(folder / "complete.json"))

    write(
        dev / "preflight.json", {"offline": {"passed": True, "path": "private"}, "host": "private"}
    )
    upstream = finish(
        dev,
        "development",
        ["warm.csv", "controls.json", "W-selection.json", "V-review.json"],
        review_eligible=approved,
    )
    write(
        root / "decision.json",
        dict(approved=approved, release=release, development_sha256=sha(dev / "complete.json")),
    )
    if approved:
        job = main / "runs" / next(specs("A"))["id"]
        write(job / "resume.json", dict(step=128000, stage=2, path="private"))
        write(job / "done.json", dict(stats={"job": job.name, "gate_min": 0.96, "raw": "private"}))
        write(job / "snapshots" / "128000.pt", "private")
        upstream = finish(
            main,
            "confirmation",
            ["warm.csv", "controls.json"],
            stages=["A", "B"],
            parent=upstream,
            decision_sha256=sha(root / "decision.json"),
        )
        finish(score, "score", SCORES, parent=upstream)
        write(score / "summary" / "predictions.json", "private")
    return dev, main, score


def test_complete_bundle(tmp_path):
    dev, main, score = _fixture(tmp_path)
    path = package_formal(tmp_path, status="COMPLETE", phase="score")
    assert path.parent == tmp_path and path.name.startswith("rq2-COMPLETE-")
    assert path.with_suffix(".zip.sha256").read_text() == f"{sha(path)}  {path.name}\n"
    with ZipFile(path) as z:
        assert set(SCORES) <= set(z.namelist())
        assert set(z.namelist()) >= {
            "summary.md",
            "decision.json",
            "dev/warm.csv",
            "dev/preflight.json",
            "dev/curves.csv",
            "main/controls.json",
            "main/jobs.csv",
        }
        assert b"128000" in z.read("main/jobs.csv")
        assert z.read("decision.json") == (tmp_path / "decision.json").read_bytes()
        assert b"private" not in b"".join(z.read(k) for k in z.namelist())
        metadata = json.loads(z.read("status.json"))
        assert metadata["receipt_sha256"] == {
            "development": sha(dev / "complete.json"),
            "confirmation": sha(main / "complete.json"),
            "score": sha(score / "complete.json"),
        }
        checks = {line[66:]: line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        assert checks == {
            k: hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist() if k != "SHA256SUMS"
        }
    assert package_formal(tmp_path, status="COMPLETE", phase="score") != path


@pytest.mark.parametrize(
    "changed",
    [
        "decision.json",
        "rq2-main/complete.json",
        "rq2-score/complete.json",
        "rq2-score/summary/primary.json",
    ],
)
def test_broken_chain_cannot_claim_success(tmp_path, changed):
    _fixture(tmp_path)
    path = tmp_path / changed
    entry = read(path)
    entry["development_sha256" if changed == "decision.json" else "parent"] = "incorrect"
    write(path, entry)
    with pytest.raises(ValueError):
        package_formal(tmp_path, status="COMPLETE", phase="score")
    assert not list(tmp_path.glob("*.zip"))
    with ZipFile(package_formal(tmp_path, status="STOPPED", phase="score")) as z:
        assert not set(SCORES).intersection(z.namelist())


@pytest.mark.parametrize("phase", ["W", "V"])
def test_gate_stops_before_confirmation(tmp_path, phase):
    if phase == "V":
        _fixture(tmp_path, approved=False)
    else:
        write(tmp_path / "decision.json", dict(release=release_id(), approved=False))
        dev = tmp_path / "rq2-dev"
        write(dev / "W-selection.json", {"selected_wd": None})
        (dev / "warm.csv").write_text("id,step\n")
    with ZipFile(package_formal(tmp_path, status="REVIEW", phase=phase)) as z:
        assert "dev/warm.csv" in z.namelist()
        assert not any(k.startswith(("main/", "summary/")) for k in z.namelist())
        assert json.loads(z.read("decision.json"))["approved"] is False
    with pytest.raises(ValueError):
        package_formal(tmp_path, status="COMPLETE", phase="score")


def test_decision_hash_and_private_metadata(tmp_path):
    _fixture(tmp_path)
    decision = tmp_path / "decision.json"
    write(decision, dict(read(decision), host="private", counts={"stable": 32, "path": "private"}))
    with pytest.raises(ValueError, match="Training receipt"):
        package_formal(tmp_path, status="COMPLETE", phase="score")
    with ZipFile(package_formal(tmp_path, status="STOPPED", phase="score")) as z:
        assert json.loads(z.read("decision.json"))["counts"] == {"stable": 32}
        assert "main/controls.json" not in z.namelist()
        assert b"private" not in z.read("dev/preflight.json")


def test_preflight_stop_needs_no_receipts(tmp_path):
    with ZipFile(
        package_formal(tmp_path, status="STOPPED", phase="gpu", reason="GPU failed")
    ) as z:
        assert json.loads(z.read("status.json"))["receipt_sha256"] == {}
        assert b"GPU failed" in z.read("summary.md")
