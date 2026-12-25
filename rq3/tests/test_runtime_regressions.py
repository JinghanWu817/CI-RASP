"""Regression cases for timing, validation, restarts and the synthetic-only preflight."""

import json
import sys
from types import SimpleNamespace as NS

import pytest

from rq3 import controller as ctl, engine, models
from rq3.tests.test_engine import Pipe, request, receipt
from rq3.tests.test_integration import TextCodec, Backend
from rq3.workflow import load


@pytest.mark.parametrize("reason", ["abort", "error"])
def test_one_failure_does_not_invalidate_four_completed(tmp_path, reason):
    rows = [request(i, seed=i + 100) for i in range(5)]
    log = tmp_path / "run.jsonl"

    class Fault(Pipe):
        def __call__(self, active):
            if len(active) == 1:
                assert active == [rows[2]]
                assert len(log.read_text().splitlines()) == 5
                raise KeyboardInterrupt()
            out = super().__call__(active)
            out[2].outputs[0].finish_reason = reason
            return out

    with pytest.raises(KeyboardInterrupt):
        engine.execute(rows, log, Fault(0), width=5)
    assert not log.with_suffix(".invalid").exists()

    class Replay(Pipe):
        def __call__(self, active):
            assert active == [rows[2]]
            return super().__call__(active)

    engine.execute(rows, log, Replay(0), width=5)
    assert all(x["correct"] for x in engine.collect(rows, [log]))
    assert [
        x["attempt"]
        for x in map(json.loads, log.read_text().splitlines())
        if x["id"] == rows[2]["id"]
    ] == [1, 2, 3]


def test_bad_completion_is_a_scored_failure_not_a_retry(tmp_path):
    rows = [request(i) for i in range(2)]
    log = tmp_path / "run.jsonl"

    class Bad(Pipe):
        def __call__(self, active):
            out = super().__call__(active)
            for r, x in zip(active, out):
                x.outputs[0].finish_reason = "repetition" if r["id"] == "r0" else "abort"
            return out

    engine.execute(rows, log, Bad(0), width=2)
    a, b = engine.collect(rows, [log])
    assert a["correct"] == 0 and a["invalid"] and a["O"] == 4 and not a["missing"]
    assert b["missing"] and b["correct"] is None and b["O"] is None
    assert len(log.read_text().splitlines()) == 4


def test_lock_only_for_broken_identity(tmp_path):
    class Broken(Pipe):
        def __call__(self, active):
            raise ValueError("configuration failure")

    path = tmp_path / "run.jsonl"
    with pytest.raises(ValueError):
        engine.execute([request()], path, Broken(0), width=1)
    assert not path.with_suffix(".invalid").exists()

    class Wrong(Pipe):
        def __call__(self, active):
            return [receipt([3, 1, 9])]

    with pytest.raises(ValueError):
        engine.execute([request()], path, Wrong(0), width=1)
    assert path.with_suffix(".invalid").exists()


def test_retry_accounting_and_distinct_timing(tmp_path):
    class Timed(Pipe):
        generate_seconds = 3.0

        def __call__(self, active):
            out = super().__call__(active)
            for item, t in zip(out, [1, 2, 2, 3, 3]):
                item.metrics = NS(arrival_time=0, finished_time=t, first_token_latency=0.1)
            return out

    log = tmp_path / "time.jsonl"
    rows = [request(i) for i in range(5)]
    engine.execute(rows, log, Timed(0), width=5)
    result = ctl.technical(engine.collect(rows, [log]))
    assert result["latency_seconds"] == 2.2
    assert result["seconds_per_completion"] == 0.6 and result["batch_wall_seconds"] == 3.0
    assert result["throughput_per_second"] == pytest.approx(5 / 3)
    assert result["ttft"] == 0.1
    engine.execute(rows, tmp_path / "no.jsonl", Pipe(0), width=5)
    assert (
        ctl.technical(engine.collect(rows, [tmp_path / "no.jsonl"]))["latency_seconds"] is None
    )


@pytest.mark.parametrize("name", ["gemma26-on", "granite8-on", "qwen36-on"])
def test_whitespace_empty_channel_with_merged_header(name):
    class Segments:
        def decode(self, ids, **kwargs):
            return "".join(
                ["", models.G_START + "\n", models.G_END, "\n", "</think>", "Yes"][i]
                for i in ids
            )

    ids = ([1, 2] if name.startswith("gemma") else [3, 4]) + [5, 0]
    answer = models.parse(models.SETTINGS[name], Segments(), ids, "stop", {0})
    assert answer["label"] == "Yes" and answer["channel"] == "empty"
    assert answer["T"] == 0 and answer["O"] == len(ids)


def test_gemma_system_switch():
    with pytest.raises(ValueError):
        models.check_mode(
            models.SETTINGS["gemma26-on"], "<|turn>system\nhello\n<turn|>\n<|turn>model\n"
        )
    with pytest.raises(ValueError):
        models.check_mode(
            models.SETTINGS["gemma26-off"],
            "<|turn>system\n<|think|>\n<turn|>\n<|turn>model\n" + models.G_START + models.G_END,
        )


def test_qwen36_decoding_is_paired():
    off = models.SETTINGS["qwen36-off"].params(111, 4096)
    assert off == models.SETTINGS["qwen36-on"].params(111, 4096)
    assert (off["temperature"], off["top_p"], off["presence_penalty"]) == (1.0, 0.95, 1.5)


def test_parse_shortfalls_warn_but_uniformly_malformed_stops_require_review():
    class Bad:
        def decode(self, ids, **kwargs):
            return "Yes."

    key = "qwen38-off"
    row = models.parse(models.SETTINGS[key], Bad(), [55, 1], "stop", {1})
    bad = dict(row, missing=False, I=50, fmt="A")
    assert models.decision({key: [bad] * 480}, models.OUTPUT_CAP) == "REVIEW"
    good = dict(bad, label="Yes", invalid=False, correct=0)
    assert models.decision({key: [good] * 480}, models.OUTPUT_CAP) == "PASS"
    assert models.decision({key: [good] * 95 + [bad] * 5}, models.OUTPUT_CAP) == "PASS"
    assert models.decision({key: [good] * 94 + [bad] * 6}, models.OUTPUT_CAP) == "PASS"
    rows = [dict(good, fmt="MD")] * 400 + [good] * 89 + [bad] * 11
    assert models.decision({key: rows}, models.OUTPUT_CAP) == "PASS"
    info = ctl.technical(rows)
    assert info["invalid"] == 11 and info["by_format"]["A"]["parse_rate"] == 0.89
    assert info["warnings"] == ["low_format_parse_rate"]


def test_calibrate_all_despite_first_review():
    visited = []

    def callback(name, cap):
        visited.append(name)
        return [dict(T=1, O=3, invalid=name == "gemma26-on", truncated=False, missing=False)]

    reports = ctl.calibrate_all(callback)
    assert reports["gemma26"]["decision"] == "REVIEW"
    assert list(reports) == list(models.CHECKPOINTS)
    assert len(visited) == 11


def test_card_assignment_by_uuid(monkeypatch):
    uuids = [f"12345678-1234-5678-1234-{i:012d}" for i in [3, 1, 0, 2]]
    cuda = NS(
        device_count=lambda: 4,
        get_device_properties=lambda k: NS(
            name="NVIDIA RTX A6000", total_memory=48 * 2**30, uuid=uuids[k]
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,2,0,5")
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda, version=NS(cuda="fake")))
    _, ordered = ctl._hardware()
    assert ordered == ["GPU-" + u for u in uuids]


@pytest.mark.parametrize(
    "key", ["qwen36", "qwen38", "gemma26", "gemma31", "exaone45", "granite30"]
)
def test_vlm_language_only_and_nested_eos(tmp_path, monkeypatch, key):
    class Dummy:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=Dummy, SamplingParams=NS))
    config = {"text_config": {"eos_token_id": [7, 8]}}
    if key != "granite30":
        config["vision_config"] = {}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "generation_config.json").write_text("{}")
    e = engine.LocalEngine(models.SETTINGS[key + "-off"], TextCodec(), tmp_path, 128, 8, 256)
    assert e.stop_ids == {7, 8, 0}
    assert e.llm.kwargs.get("language_model_only", False) == (key != "granite30")


def test_resumable_report_reuses_only_identical_outputs(tmp_path, monkeypatch):
    from rq3 import analysis

    summary = dict(
        settings={
            "x": {
                "H1": {
                    "P": {"estimate": 1 / 3},
                    "hits": 7,
                    "passed": True,
                    "sparse_review_required": True,
                }
            }
        },
        replication={},
    )
    monkeypatch.setattr(analysis, "summarize", lambda *a, **kw: summary)
    ctl.make_report(tmp_path, [], draws=2, appendix=False)
    path = tmp_path / "summary.md"
    original = path.read_text()
    assert "Sparse" in original and "review" in original
    path.unlink()
    for _ in range(2):
        ctl.make_report(tmp_path, [], draws=2, appendix=False)
        assert path.read_text() == original and "0.3333 |" in original
    path.write_text("conflict")
    with pytest.raises(ValueError):
        ctl.make_report(tmp_path, [], draws=2, appendix=False)
    assert path.read_text() == "conflict"


def test_smoke_authorization_is_independent_and_disjoint(tmp_path, monkeypatch):
    from rq3 import smoke

    work = tmp_path / "smoke"
    approval = tmp_path / "approval.json"
    before = dict(models.STUDY["switches"])
    auth = dict(
        approved=True,
        stage="smoke",
        workdir=str(work),
        study=smoke.fingerprint(),
        license_reviewed=True,
        models={},
    )
    for change in (
        {"approved": False},
        {"stage": "evaluate"},
        {"workdir": "not this directory"},
        {"inputs": "test"},
    ):
        approval.write_text(json.dumps({**auth, **change}))
        with pytest.raises(PermissionError):
            smoke.run(work, approval)
    work.mkdir()
    approval.write_text(json.dumps(auth))
    with pytest.raises((PermissionError, FileExistsError)):
        smoke.run(work, approval)
    assert models.STUDY["switches"] == before


def test_smoke_templates_mock_one_batch(monkeypatch, tmp_path):
    from rq3 import smoke

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=Backend, SamplingParams=NS))
    for s in models.SETTINGS.values():
        tok = TextCodec(gemma=s.family == "gemma")
        path = tmp_path / s.name
        path.mkdir()
        (path / "config.json").write_text('{"eos_token_id":0}')
        rows = smoke.fixture(s, tok, 0)
        assert len(rows) == 8 and all(x["panel"] == "synthetic" for x in rows)
        assert all("correct" not in x and "answer" not in x for x in rows)
        e = engine.LocalEngine(s, tok, path, 128, 8, 4096)
        e.monitor = NS(reset=lambda: None, _sample=lambda: None, peak=1)
        out = smoke.probe(rows, e)
        assert out["n"] == 8 and out["parse_rate"] == 1.0
        assert "scratch" not in str(out) and "Yes" not in str(out)


def test_crash_midway_through_flushing_a_batch(tmp_path, monkeypatch):
    rows = [request(i) for i in range(3)]
    log = tmp_path / "shard.jsonl"
    original = engine.output

    def interrupted(tokenizer, row, reply, stop):
        if row["id"] == "r1":
            raise KeyboardInterrupt()
        return original(tokenizer, row, reply, stop)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "output", interrupted)
        with pytest.raises(KeyboardInterrupt):
            engine.execute(rows, log, Pipe(0), width=3)
    assert load(log)["id"] == "r0"

    class Replay(Pipe):
        def __call__(self, active):
            assert active == rows[1:]
            return super().__call__(active)

    engine.execute(rows, log, Replay(0), width=3)
    records = engine.collect(rows, [log])
    assert [r["attempts"] for r in records] == [1, 2, 2]
    assert ctl.technical(records)["batch_wall_seconds"] is None
    assert not log.with_suffix(".pending").exists()
    log.write_bytes(log.read_bytes().replace(b'"Yes"', b'"No"'))
    with pytest.raises(engine.IntegrityError):
        engine.execute(rows, log, Replay(0), width=3)
    assert log.with_suffix(".invalid").exists()


def test_synthetic_only_orchestration_with_fake_workers(monkeypatch, tmp_path):
    from rq3 import smoke
    from rq3.tests.test_gates_new import fake_launch

    work = tmp_path / "synthetic"
    approval = tmp_path / "approval.json"
    registry = {
        k: dict(path=str(tmp_path / k), sha256="fake", width=8) for k in models.CHECKPOINTS
    }
    auth = dict(
        approved=True,
        stage="smoke",
        workdir=str(work.resolve()),
        study=smoke.fingerprint(),
        license_reviewed=True,
        models=registry,
    )
    approval.write_text(json.dumps(auth))
    before = dict(models.STUDY["switches"])
    mock_ids = ["uu1", "uu2", "uu3", "uu4"]

    def mock_launch(commands, target):
        assert target is smoke._worker
        assert [u for cmd in commands for u in cmd[3]] == mock_ids
        for dest, name, i, ids, model in commands:
            assert dest == work and len(ids) == models.SETTINGS[name].tp
            assert model == registry[models.SETTINGS[name].key]
        fake_launch(commands, target)

    monkeypatch.setattr(smoke, "_hardware", lambda: ("mock", mock_ids))
    monkeypatch.setattr(smoke, "_spawn", mock_launch)
    monkeypatch.setattr(smoke, "versions", lambda: {"mock": True})
    monkeypatch.setattr(smoke, "check_registry", lambda r: None)
    smoke.run(work, approval)
    report = load(work / "smoke.json")
    assert set(report["replicas"]) == {
        f"{s.name}-{i}.json" for s in models.SETTINGS.values() for i in range(4 // s.tp)
    }
    assert {f.name for f in work.iterdir()} == set(report["replicas"]) | {"smoke.json"}
    assert models.STUDY["switches"] == before
