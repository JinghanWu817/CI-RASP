"""Exercise the single lab command in process. Use only local fixtures.

The fixture replaces the remote Hub, CUDA workers and input scale. The actual CLI,
downloads, gates, shard journals, aggregators, report writer and ZIP run on CPU.
"""

import json
import os
import sys
from collections import Counter
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

from rq3 import __main__ as cli
from rq3 import (
    automatic,
    controller,
    delivery,
    engine,
    models,
    panels,
    smoke,
    upstream,
    workflow,
)
from rq3.tests.test_upstream import hub  # noqa: F401
from rq3.tests.test_external_stats import _tree
from rq3.tests.test_gates_new import UUIDS, fake_launch
from rq3.tests.test_integration import TextCodec


def _invoke(case, code=0):
    if code:
        with pytest.raises(SystemExit) as err:
            cli.main()
        assert err.value.code == code
    else:
        cli.main()
    assert all(x is True for x in models.STUDY["switches"].values())
    outcome = {0: "COMPLETE", 3: "REVIEW", 130: "INTERRUPTED"}[code]
    path = case.work / f"rq3-{outcome}.zip"
    assert delivery.verify_package(path).is_file()
    with ZipFile(path) as archive:
        assert not archive.testzip()
        data = b"\n".join(archive.read(i) for i in archive.namelist())
        for secret in (
            b"private-fixture",
            b"fake-private",
            b"scratch",
            b"WEIGHT-A",
            b"n_Ab.2Eoo",
            b"I cannot determine",
            b"HF_TOKEN=",
            str(case.work).encode(),
        ):
            assert secret not in data
        status = json.loads(archive.read("status.json"))
        assert status["status"] == outcome
        return status, json.loads(archive.read("technical.json"))


def _prepare(folder, auth):
    """One block per base panel, one real A/H timing batch and toy taxonomy trees."""
    assert workflow.file_hash(auth["exclusions"]) == auth["exclusions_sha256"]
    assert workflow.file_hash(auth["ncbi_zip"]) == upstream.ncbi.SHA256[upstream.ncbi.SNAPSHOT]
    folder.mkdir()
    files = ["taxonomy.json"]
    workflow.save(
        folder / files[0],
        dict(
            selected={"4": 1},
            calibration_trees=4,
            distinct_parents=1,
            max_per_parent=1,
            matches_reference=False,
        ),
    )
    sizes = {}
    for cal in (True, False):
        split = "calibration" if cal else "test"
        trees = list(panels.generate(4715, cal, set(), small=True))
        base = []
        for panel, n in (("natural", 32), ("paired", 32), ("extra", 8)):
            base.extend([x for x in trees if x["panel"] == panel][:n])
        for name, s in models.SETTINGS.items():
            rows = []
            for row in base:
                if not s.accepts(row):
                    continue
                for b in range(25 if row["panel"] == "extra" else 1):
                    uid = engine.sha(
                        [name, row["block"], b, row["variant"], row["query"], row["fmt"]]
                    )
                    rows.append(
                        dict(
                            row,
                            id=uid,
                            setting=name,
                            block=f"{row['block']}-{b}",
                            first="A",
                            distance=12,
                            k_src=5,
                            k_dst=5,
                            vis_src="full",
                            vis_dst="full",
                        )
                    )
            if s.external_views():
                for i in range(4 if cal else 1):
                    for row in _tree(i + 1, settings=(name,)):
                        rows.append(
                            {
                                k: v
                                for k, v in row.items()
                                if k
                                not in (
                                    "correct",
                                    "missing",
                                    "invalid",
                                    "truncated",
                                    "I",
                                    "T",
                                    "O",
                                    "U",
                                    "cap",
                                    "all_attempt_seconds",
                                    "timing_complete",
                                )
                            }
                        )
            for row in rows:
                row.update(L=3, ids_sha256=engine.sha([4, 1, 0]), split=split)
            assert Counter(r["panel"] for r in rows) == s.counts(cal, trees=1)
            key = f"{split}-{name}.jsonl"
            files.append(key)
            sizes[key] = dict(n=len(rows), max_length=3)
            workflow.write_rows(folder / key, rows)
    workflow.save(
        folder / "input.json",
        dict(
            inputs=workflow.sealed(folder, files, workflow.fingerprint()),
            models=workflow.load(auth["registry"]),
            sizes=sizes,
            templates={k: "fixture" for k in models.CHECKPOINTS},
            ncbi_trees=1,
            versions=workflow.versions(),
            exclusions=auth["exclusions_sha256"],
        ),
    )


class Codec(TextCodec):
    def decode(self, ids, **kw):
        return "I cannot determine" if list(ids) == [8] else super().decode(ids, **kw)


@pytest.fixture
def case(tmp_path, monkeypatch, hub):
    work = tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["lab-rq3", "run", "--workdir", str(work), "--approve-rq3"]
    )
    monkeypatch.delenv("RQ2_WORKDIR", raising=False)
    state = NS(
        work=work, calls=Counter(), launched=[], failure=None, urls=hub[1], fail_once=True
    )
    for mod in (controller, smoke):
        monkeypatch.setattr(mod, "_hardware", lambda: (dict(family="Ada", cuda="12.9"), UUIDS))
    for mod in (controller, smoke, workflow):
        monkeypatch.setattr(mod, "versions", lambda: {"vllm": "0.20.0"})
    counts = models.Setting.counts

    def mini(s, calibration, *, trees=100):
        d = counts(s, calibration, trees=trees)
        return {p: {"extra": 200, "paired": 32, "natural": 32}.get(p, v) for p, v in d.items()}

    monkeypatch.setattr(models.Setting, "counts", mini)
    monkeypatch.setattr(workflow, "prepare", _prepare)
    # Full per-height quotas and real tokenizers are tested separately.
    monkeypatch.setattr(
        workflow, "validate_matrix", lambda rows, *_: state.calls.update(validated=len(rows))
    )

    def fake_smoke(commands, target):
        assert "HF_TOKEN" not in os.environ and "HUGGING_FACE_HUB_TOKEN" not in os.environ
        state.calls["smoke"] += 1
        fake_launch(commands, target)
        if state.failure == "smoke":
            path, name, i, *_ = commands[0]
            f = path / f"{name}-{i}.json"
            obj = workflow.load(f)
            del obj["receipt_sha256"]
            obj["verified_inputs"] = 7
            (path / "private-fixture.log").write_text("scratch")
            f.write_text(json.dumps(dict(obj, receipt_sha256=engine.sha(obj))))

    monkeypatch.setattr(smoke, "_spawn", fake_smoke)

    class Pipe:
        tokenizer = Codec()
        stop_ids = {0}
        session = "fixture"
        peak_gb = 14.0
        generate_seconds = 0.4

        def __init__(self, split, cap):
            self.phase, self.cap = split, cap

        def __call__(self, rows):
            if (
                state.failure == "evaluate"
                and self.phase == "test"
                and len(state.launched) > 2
                and state.fail_once
            ):
                state.fail_once = False
                raise KeyboardInterrupt
            replies = []
            for row in rows:
                s = models.SETTINGS[row["setting"]]
                state.calls[self.phase, s.name, self.cap, row["id"]] += 1
                header = [] if not s.on else ([4, 2, 5] if s.family == "gemma" else [2, 3])
                answer = 8 if row["fmt"] == "prior" else 1
                retry = (
                    state.failure in ("repeat", "calibrate")
                    and self.phase == "calibration"
                    and s.name == "gemma26-on"
                    and (self.cap == 4096 or state.failure == "calibrate")
                )
                out = NS(
                    token_ids=header + [answer, 0], finish_reason="length" if retry else "stop"
                )
                replies.append(NS(outputs=[out], prompt_token_ids=[4, 1, 0]))
            return replies

    def spawn(commands):
        for folder, task, ids, file, i, n, model, cap, context, template in commands:
            name, split, which = task
            if split == "test":
                state.launched.append(file.name)
            rows = controller.schedule(
                workflow.read_rows(folder / f"{split}-{name}.jsonl"), which
            )
            part = engine.distribute(rows, n)[i]
            engine.execute(part, file, Pipe(split, cap), width=16)

    monkeypatch.setattr(controller, "_spawn", spawn)
    write = controller._publish

    def publish(path, content):
        if state.failure == "report" and path.name == "summary.md" and state.fail_once:
            state.fail_once = False
            raise KeyboardInterrupt
        write(path, content)

    monkeypatch.setattr(controller, "_publish", publish)
    real_report = controller.make_report
    monkeypatch.setattr(controller, "make_report", lambda w, r, **_: real_report(w, r, draws=4))
    return state


def test_one_delivery(case):
    status, stats = _invoke(case)
    assert status["stage"] == "package"
    assert len(stats["smoke"]["replicas"]) == 26 and len(stats["calibration"]) == 8
    assert case.calls["validated"] > 1000
    for key in models.EXTERNAL:
        off = stats["calibration"][key]["rounds"]["4096"][key + "-off"]
        assert off["prior"]["n"] == 16 and off["prior"]["refusal_rate"] == 1
        assert off["tree"]["parse_rate"] == 1 and off["parse_rate"] < 1
    before = case.calls.copy()
    _invoke(case)
    assert case.calls == before
    archive = case.work / "rq3-COMPLETE.zip"
    with ZipFile(archive) as z:
        assert len(json.loads(z.read("results.json"))["settings"]) == 11
    archive.write_bytes(b"bad")
    with pytest.raises(ValueError):
        delivery.verify_package(archive)


@pytest.mark.parametrize("phase", ["smoke", "calibrate", "repeat"])
def test_gate_or_retry(case, phase):
    case.failure = phase
    status, stats = _invoke(case, 0 if phase == "repeat" else 3)
    if phase == "smoke":
        assert status["stage"] == "smoke" and stats["smoke"]["issues"]
        assert not (case.work / "study").exists()
    else:
        assert set(stats["calibration"]) == set(models.CHECKPOINTS)
        result = stats["calibration"]["gemma26"]
        assert set(result["rounds"]) == {"4096", "8192"}
        assert result["transitions"] == [
            "REPEAT_8192",
            "PASS" if phase == "repeat" else "REVIEW",
        ]
        assert result["cap"] == 8192 and result["passed"] == (phase == "repeat")
        assert all(v["cap"] == 4096 for k, v in stats["calibration"].items() if k != "gemma26")
    if phase != "repeat":
        assert not case.launched
        before = case.calls.copy()
        _invoke(case, 3)
        assert case.calls == before and not case.launched


@pytest.mark.parametrize("phase", ["evaluate", "report"])
def test_interrupted_original_command_continues(case, phase):
    case.failure = phase
    status, _ = _invoke(case, 130)
    assert status["stage"] == phase
    previous = case.launched.copy()
    previous_count = len(case.urls)
    _invoke(case)
    assert case.launched.count(previous[0]) == 1
    assert len(case.urls) == previous_count and case.calls["smoke"] == 11
    assert max(v for k, v in case.calls.items() if isinstance(k, tuple)) == 1
    if phase == "report":
        assert previous == case.launched


def test_one_delivery_without_token(case, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    status, info = _invoke(case)
    assert status["stage"] == "package"
    assert info["preflight"]["hub_auth"] == "anonymous"
    assert info["preflight"]["hub_access"] == dict.fromkeys(models.CHECKPOINTS, True)
    assert len(workflow.load(case.work / "registry.json")) == 8
    assert case.calls["smoke"] == 11


def test_anonymous_denial_stops_before_download(case, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    old = upstream._open

    def blocked(url, *args):
        if url.endswith("gemma-4-26B-A4B-it/auth-check"):
            raise PermissionError()
        return old(url, *args)

    monkeypatch.setattr(upstream, "_open", blocked)
    status, _ = _invoke(case, 3)
    assert status["failure"]["code"] == "HF_ACCESS_GEMMA26"
    assert all("/api/models/" in url for url, _ in case.urls)
    assert not (case.work / "registry.json").exists() and not case.launched


def test_frozen_run_requires_approval(tmp_path):
    with pytest.raises(PermissionError, match="--approve-rq3"):
        automatic.run(tmp_path / "not-created", approved=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("flag", sorted(models.STUDY["switches"]))
def test_closed_switch_blocks_approved_run(tmp_path, monkeypatch, flag):
    monkeypatch.setitem(models.STUDY["switches"], flag, False)
    monkeypatch.setattr(automatic.Pipeline, "run", lambda _: pytest.fail("Reached preflight"))
    with pytest.raises(PermissionError, match="disabled"):
        automatic.run(tmp_path / "not-created", approved=True)
    assert not list(tmp_path.iterdir())


def test_bad_fingerprint_stops_before_workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(automatic.Pipeline, "run", lambda _: pytest.fail("Reached preflight"))
    monkeypatch.setattr(workflow, "compute_fingerprint", lambda: "0" * 64, raising=False)
    with pytest.raises(ValueError, match="RQ3 release fingerprint mismatch"):
        automatic.run(tmp_path / "not-created", approved=True)
    assert not list(tmp_path.iterdir())


def test_crash_does_not_export_exception_or_work_tree(case, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("HF_TOKEN=fake-private, private-fixture")

    monkeypatch.setattr(smoke, "_spawn", fail)
    status, info = _invoke(case, 3)
    assert status["stage"] == "smoke" and status["failure"]["code"] == "RuntimeError"
    assert info["replica_files"] == 0
    assert not case.launched


def test_resume_rejects_changed_calibration(case):
    case.failure = "evaluate"
    _invoke(case, 130)
    launched = len(case.launched)
    p = case.work / "study" / "calibration.json"
    p.write_text(p.read_text() + " ")
    status, _ = _invoke(case, 3)
    assert status["stage"] == "preflight" and len(case.launched) == launched


def test_bundle_payload_not_just_outer_digest(case):
    case.failure = "smoke"
    _invoke(case, 3)
    archive = case.work / "rq3-REVIEW.zip"
    with ZipFile(archive, "a") as z:
        z.writestr("unrelated.jsonl", "private-fixture")
    archive.with_suffix(".zip.sha256").write_text(
        workflow.file_hash(archive) + "  " + archive.name + "\n"
    )
    with pytest.raises(ValueError, match="Unexpected"):
        delivery.verify_package(archive)


def test_worker_exit_diagnostic_only_identifies_setting_and_replica():
    err = controller.WorkerFailure(
        ("private-fixture", ("qwen36-on", "test", ("extra",)), [], "private-fixture", 1), -9
    )
    assert err.code == "WORKER_QWEN36_ON_1_SIGNAL_9"


def test_fallback_token_cleared_before_smoke(case, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "fake-private")
    status, _ = _invoke(case)
    assert status["stage"] == "package"
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ


def test_both_tokens_cleared_even_when_download_fails(case, monkeypatch):
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "fake-private")

    def fail(work):
        raise upstream.UpstreamError("ASSET_CHECKSUM")

    monkeypatch.setattr(upstream, "download", fail)
    status, _ = _invoke(case, 3)
    assert status["stage"] == "download"
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ and "HF_TOKEN" not in os.environ
