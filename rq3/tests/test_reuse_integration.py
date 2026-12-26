"""Replay a sealed flex REVIEW on CPU, with separate assets, source and destination."""

import json
import sys

import pytest

from rq3 import __main__ as cli
from rq3 import controller, models, recheck, smoke, upstream, workflow
from rq3.tests.test_one_command import _invoke, case  # noqa: F401
from rq3.tests.test_upstream import hub  # noqa: F401


def _snapshot(*roots):
    return {
        path: workflow.file_hash(path)
        for root in roots
        for path in root.rglob("*")
        if path.is_file()
    }


def _command(case, monkeypatch, *flags):
    monkeypatch.setattr(
        sys, "argv", ["lab-rq3", "run", "--workdir", str(case.work), "--approve-rq3", *flags]
    )


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--approve-rq3"],
        ["run", "--approve-rq3", "--reuse-calibration", "/missing", "--fresh-calibration"],
        ["audit", "--reuse-calibration", "/missing", "--approve-rq3"],
        ["audit", "--fresh-calibration"],
    ],
)
def test_explicit_source_required(monkeypatch, tmp_path, args):
    work = tmp_path / "unused"
    monkeypatch.setattr(sys, "argv", ["lab-rq3", *args, "--workdir", str(work)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and not work.exists()


@pytest.fixture
def old(case, monkeypatch):
    # The lab downloaded snapshots into run/, then ran flex in a sibling directory.
    assets = case.work
    case.failure = "calibrate"
    _invoke(case, 3)
    source = case.work = assets.parent / "run-32k-flex"
    case.failure = "prior_marker"
    monkeypatch.setenv("RQ3_ASSET_WORKDIR", str(assets))
    _command(case, monkeypatch, "--fresh-calibration")
    with monkeypatch.context() as legacy:
        for mod in (workflow, controller, smoke):
            legacy.setattr(mod, "fingerprint", lambda: recheck.SOURCE_STUDY)
        legacy.setattr(
            controller,
            "decision",
            lambda data, cap: models.decision(data, cap, allow_prior_exception=False),
        )
        status, info = _invoke(case, 3)
    assert status["stage"] == "calibrate" and status["failure"] is None
    assert status["study"] == recheck.SOURCE_STUDY
    assert info["previous_input_digests"] == "verified"
    assert [k for k, v in info["calibration"].items() if not v["passed"]] == ["granite8"]
    off = info["calibration"]["granite8"]["rounds"]["32768"]["granite8-off"]
    assert off["prior"]["unexpected"] == 1 and off["tree"]["unexpected"] == 0
    assert not case.launched
    case.failure = None
    case.work = assets.parent / "new"
    case.calls.clear()
    case.urls.clear()
    case.dispatches.clear()
    monkeypatch.delenv("RQ3_ASSET_WORKDIR")
    monkeypatch.setattr(recheck, "SOURCE_ZIP", workflow.file_hash(source / "rq3-REVIEW.zip"))
    # The miniature fixture has synthetic token IDs and reduced panel quotas.
    monkeypatch.setattr(recheck, "_check_tokens", lambda meta, rows_by_name: None)
    _command(case, monkeypatch, "--reuse-calibration", str(source))
    return source


def test_audit_and_resume_on_different_allocation(case, old, monkeypatch, capsys):
    original = _snapshot(old, old.parent / "run")
    capsys.readouterr()
    with monkeypatch.context() as audit:
        audit.setattr(sys, "argv", ["lab-rq3", "audit", "--reuse-calibration", str(old)])
        cli.main()
    out = capsys.readouterr().out
    summary = json.loads(out)
    assert summary["source_decision"] == "REVIEW" and summary["decision"] == "PASS"
    assert summary["invalid_prior_channels"] == {"granite8-off": 1}
    assert summary["new_calibration_calls"] == 0 and summary["logical_shards"] == 26
    assert summary["review_sha256"] == workflow.file_hash(old / "rq3-REVIEW.zip")
    assert str(old) not in out and "n_Ab.2Eoo" not in out
    assert not case.work.exists() and not case.dispatches and not case.calls["smoke"]
    assert original == _snapshot(old, old.parent / "run")

    case.failure = "evaluate"
    case.devices[:] = case.devices[:2]
    status, tech = _invoke(case, 130)
    assert status["stage"] == "evaluate" and len(tech["smoke"]["replicas"]) == 13
    sealed = case.work / "study/calibration.json"
    first_digest = workflow.file_hash(sealed)
    new = workflow.load(sealed)
    previous = workflow.load(old / "study/calibration.json")
    assert previous["decision"] == "REVIEW" and new["decision"] == "PASS"
    assert new["readjudication"] == summary
    assert new["receipts"]["files"] == previous["receipts"]["files"]
    assert new["receipts"]["source"] == workflow.file_hash(case.work / "study/input.json")
    assert new["receipts"]["source"] != previous["receipts"]["source"]
    assert new["weights"]["granite8"]["rounds"] == previous["weights"]["granite8"]["rounds"]
    completed = case.launched[0]
    case.devices.reverse()
    status, tech = _invoke(case)
    assert status["status"] == "COMPLETE" and case.launched.count(completed) == 1
    assert len(tech["calibration"]) == 8 and tech["calibration"]["granite8"]["passed"]
    assert tech["readjudication"] == summary
    assert first_digest == workflow.file_hash(sealed)
    assert case.dispatches and all(split == "test" for split, *_ in case.dispatches)
    assert not case.urls and original == _snapshot(old, old.parent / "run")
    calls = case.calls.copy()
    _invoke(case)
    assert calls == case.calls


@pytest.mark.parametrize("damage", ["receipt", "formal_started", "archive", "summary", "pending"])
def test_damaged_source_never_falls_back_to_generation(case, old, damage):
    if damage == "receipt":
        path = next((old / "study").glob("calibration-all-granite8-off-*.jsonl"))
        path.write_bytes(path.read_bytes() + b" ")
    elif damage == "formal_started":
        (old / "study/evaluation-identity.json").write_text("{}")
    elif damage == "summary":
        dest = old / "study/calibration.json"
        data = workflow.load(dest)
        data["weights"]["granite8"]["rounds"]["32768"]["granite8-off"]["unexpected"] = 0
        dest.write_text(json.dumps(data))
        seal = old / "calibrate.done"
        seal.write_text(json.dumps(dict(workflow.load(seal), sha256=workflow.file_hash(dest))))
    elif damage == "pending":
        (old / "study/calibration-all-granite8-off-32768-0.pending").write_text("[]")
    else:
        (old / "rq3-REVIEW.zip").write_bytes(b"damaged")
    original = _snapshot(old)
    status, _ = _invoke(case, 3)
    assert status["status"] == "REVIEW"
    assert not case.urls and not case.dispatches and not case.calls["smoke"]
    assert not (case.work / "study/evaluation.json").exists()
    assert original == _snapshot(old)


def test_wrong_gpu_does_not_pin_the_wrong_environment(case, old, monkeypatch):
    # An allocation mistake should be recoverable without changing the work path.
    runtime = upstream._runtime
    with monkeypatch.context() as wrong:
        wrong.setattr(upstream, "_runtime", lambda: dict(runtime(), family="A6000"))
        status, _ = _invoke(case, 3)
    assert status["stage"] == "preflight" and not (case.work / "environment.json").exists()
    assert not case.dispatches and not case.calls["smoke"]
    status, tech = _invoke(case)
    assert status["status"] == "COMPLETE"
    assert tech["environment"] == workflow.load(old / "environment.json")
    assert case.dispatches and all(split == "test" for split, *_ in case.dispatches)
    assert not case.calls["smoke"]  # Original four GPU UUIDs are still covered.


def test_lost_imported_decision_blocks_an_interrupted_run(case, old):
    case.failure = "evaluate"
    _invoke(case, 130)
    destination = case.work / "study/calibration.json"
    destination.unlink()
    prior = case.dispatches.copy()
    status, _ = _invoke(case, 3)
    assert status["status"] == "REVIEW" and case.dispatches == prior
    assert not destination.exists()
    assert workflow.load(old / "study/calibration.json")["decision"] == "REVIEW"
