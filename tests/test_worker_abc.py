"""Exercise the worker's real schedule and checkpoint I/O with counters only."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from ci_rasp import seal
from ci_rasp.rq2 import worker
from ci_rasp.rq2.persistence import load
from ci_rasp.formats import FORMATS


class Counter:
    value = 0

    def to(self, device):
        return self

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


class Bank:
    digest = "mock-order"
    x = SimpleNamespace(size=lambda axis: 5)

    def __init__(self, name, fmts, device, alternate=None):
        self.name, self.fmts = name, fmts

    def batches(self, t, seed, warm, microbatch):
        return t


def _evaluate(net, bank, *, binding_only=False, detailed=False, limit=None, prediction_hash=False):
    t = net.base.value
    rows = {}
    for fmt in bank.fmts:
        if binding_only:
            # The parent passes early but ends below threshold in N.
            hits = 7920
            if bank.name == "dv" and t == 24000 and fmt == "N":
                hits = 7360
            elif bank.name == "probe":
                hits = 8000
            rows[fmt] = dict(
                views=1000,
                questions=8000,
                hits=hits,
                bind=hits / 8000,
                src=1,
                dst=hits / 8000,
                binding_ce=0.1,
            )
        else:
            rows[fmt] = dict(J=0.5, bind=0.87, acc=0.7)
            if prediction_hash:
                rows[fmt]["pred_sha256"] = sha256(f"{fmt}:{t}".encode()).hexdigest()
            if detailed:
                rows[fmt].update(tree_j=[], endpoint_hits=[], pred=[])
    return rows


def _job(phase, parent=None, fmt="mix", depth=4, pe="rope"):
    warm = phase == "P"
    row = dict(
        signature="test",
        id=f"{phase}01-L{depth}-{pe}-{fmt}",
        phase=phase,
        seed=0,
        block=0,
        depth=depth,
        pe=pe,
        wd=0.3,
        fmt=fmt,
        order=not warm,
        tau=24000,
        mode="fixed" if warm else "fork",
        warm_steps=24000 if warm else 0,
        joint_steps=0 if warm else 128000,
    )
    if parent:
        row.update(parent_id=parent["job"], parent_sha256=parent["stage1_sha256"])
    return row


@pytest.fixture
def harness(monkeypatch, tmp_path):
    events = SimpleNamespace(stop=None, steps={}, starts=[])
    sets = {name: name for name in ("train", "alternate", "dv", "probe", "dev", "dev4", "fresh")}

    def update(net, head, opt, params, t, warm, lr):
        if (warm, t) == events.stop:
            raise InterruptedError
        assert opt.value == t - 1
        if not warm:
            assert head.value == t - 1
            head.value += 1
        if t == 1 or t % 1000 == 0:
            events.steps[warm, t] = lr
        if t == 1:
            events.starts.append((warm, net.base.value))
        net.base.value += 1
        opt.value += 1
        return dict(tokens=np.int64(64 * (3 if warm else 4)))

    def arm(*args):
        model = Counter()
        model.base = Counter()
        return model

    monkeypatch.setattr(worker, "Arm", arm)
    monkeypatch.setattr(worker, "Bank", Bank)
    monkeypatch.setattr(worker, "head_init", lambda seed: Counter())
    monkeypatch.setattr(worker, "optimizer", lambda *args: (Counter(), []))
    monkeypatch.setattr(worker, "update", update)
    monkeypatch.setattr(worker, "evaluate", _evaluate)
    monkeypatch.setattr(worker, "matched_controls", lambda *args: {})
    monkeypatch.setattr(
        worker,
        "_joint_probe",
        lambda net, sets, fmts, device: {
            f: dict(matched=dict(J=0.75, bind=0.9, acc=0.8)) for f in fmts
        },
    )
    monkeypatch.setattr(worker, "print", lambda *args, **kwargs: None, raising=False)

    def run(job, **settings):
        return worker.run_job(job, sets, tmp_path / job["id"], "cpu", settings)

    return run, events


def test_interrupted_parent_finishes_all_24k_and_preserves_decoder(harness, tmp_path):
    run, events = harness
    job = _job("P")
    out = tmp_path / job["id"]
    events.stop = (True, 13001)
    with pytest.raises(InterruptedError):
        run(job)
    events.stop = None
    prefix = run(job)
    assert events.starts == [(True, 0)]
    assert events.steps[True, 12000] == pytest.approx(3e-4)
    assert events.steps[True, 18000] == pytest.approx((3e-4 + 3e-5) / 2)
    assert events.steps[True, 24000] == pytest.approx(3e-5)
    assert prefix["gate_step"] == 24000 and prefix["gate_status"] == "PARENT_FIXED"
    assert prefix["joint_steps"] == 0 and not (out / "frames").exists()
    assert prefix["by_format"]["N"]["first_pass"] == 2000
    assert prefix["by_format"]["N"]["gate_status"] == "BELOW_GATE_FIXED"
    assert len(list((out / "gates").glob("*.json"))) == 24
    record = json.loads((out / "gates/024000.json").read_text())
    assert record["formats"]["N"]["hits"] == 7360
    assert record["probe"]["N"]["hits"] == 8000
    assert prefix["token_totals"] == {"1": 24000 * 64 * 3, "2": 0}
    assert run(job)["stage1_sha256"] == prefix["stage1_sha256"]
    (out / "stage1.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        run(job)


def test_paired_branches_share_prefix_and_start_predictions(harness, tmp_path):
    run, events = harness
    prefix = run(_job("P", depth=2))
    a = _job("A", prefix, depth=2)
    b = _job("B", prefix, fmt="N", depth=2)
    mixed = run(a, log_every=8000, resume_every=16000)
    events.stop = (False, 16001)
    with pytest.raises(InterruptedError):
        run(b, log_every=8000, resume_every=16000)
    events.stop = None
    result = run(b, log_every=8000, resume_every=16000)
    assert events.starts == [(True, 0), (False, 24000), (False, 24000)]
    for summary in (mixed, result):
        assert summary["stage1_sha256"] == summary["parent_sha256"] == prefix["stage1_sha256"]
        assert summary["token_totals"] == {"1": 24000 * 64 * 3, "2": 128000 * 64 * 4}
        assert summary["padding_totals"] == {"1": 24000 * 64 * 2, "2": 128000 * 64}
        root = tmp_path / summary["job"]
        assert load(root / "snapshots/000000.pt")["model"] == load(root / "stage1.pt")["model"]
        assert load(root / "snapshots/128000.pt")["model"] == {"value": 152000}
    assert events.steps[False, 128000] == pytest.approx(3e-5)
    assert mixed["gate_rates"] == prefix["gate_rates"]
    assert mixed["by_format"] == prefix["by_format"]
    assert result["gate_status"] == "BELOW_GATE_FIXED"
    assert result["first_pass"] == 2000 and result["gate_step"] == 24000
    assert result["train_gap"] == pytest.approx(0.08)
    assert result["final_bind"] == {"N": 0.87}
    assert result["gate_rates"] == {"N": 0.92}
    retain = (0, 2000, 4000, 8000, 16000, 112000, 120000, 128000)
    assert result["retention"] == {str(t): 0.99 if t else 0.92 for t in retain}
    assert mixed["retention"]["0"] == prefix["gate_rates"]
    for t in retain:
        assert mixed["retention"][str(t)]["N"] == result["retention"][str(t)]
    frames = {
        int(p.stem): json.loads(p.read_text())
        for p in (tmp_path / b["id"] / "frames").glob("*.json")
    }
    assert sorted(frames) == [0, 250, 500, 1000, *range(2000, 128001, 2000)]
    assert sorted(t for t, row in frames.items() if "cross_fresh" in row) == [
        0,
        8000,
        32000,
        64000,
        128000,
    ]
    for row in frames.values():
        assert set(row["fresh"]) == set(row["dev4"]) == set(row["matched"]) == {"N"}
        if "cross_fresh" in row:
            assert set(row["cross_fresh"]) == set(FORMATS)
    zero = json.loads((tmp_path / a["id"] / "frames/000000.json").read_text())
    assert "cross_fresh" not in zero
    assert zero["fresh"] == frames[0]["cross_fresh"]
    assert zero["fresh"]["N"]["pred_sha256"] == sha256(b"N:24000").hexdigest()
    assert "pred_sha256" not in frames[8000]["cross_fresh"]["N"]

    from ci_rasp.rq2 import diagnostics, costs

    rows, cross, controls = [], {}, {}
    gates = list(diagnostics._parents(tmp_path / prefix["job"], _job("P", depth=2), prefix, rows))
    assert len(rows) == 8 * 24 and len(gates) == 8
    n = next(g for g in gates if g["format"] == "N")
    assert n["first_pass"] == 2000 and n["drop"] == pytest.approx(0.07)
    for job, summary in ((a, mixed), (b, result)):
        status = costs.training_record(
            job, dict(stats=summary, signature=job["signature"]), dict(stats=prefix)
        )
        assert status["stable_parent"] is False
        trends = list(diagnostics._joint(tmp_path / job["id"], job, rows, cross, controls))
        assert {r["format"] for r in trends} == (set(FORMATS) | {"mix"} if job == a else {"N"})
        assert all(r["direction"] == "flat" and r["slope_per_1k"] == 0 for r in trends)
    assert len(cross) == 40 and controls.keys() == {a["id"], b["id"]}
    assert controls[a["id"]]["N"]["training_only"]["train_minus_dev"]["J"] == 0.25

    # The controller must find every declared checkpoint and diagnostic on disk.
    baseline = {}
    for job in (_job("P", depth=2), a, b):
        path = tmp_path / job["id"]
        emitted = {
            p.relative_to(path).as_posix()
            for pattern in ("stage1.*", "snapshots/*", "frames/*", "gates/*")
            for p in path.glob(pattern)
        }
        assert emitted == set(seal.artifacts(job))
        seal._verify_start(path, job, baseline)


def test_nope_parent_is_paired_only_with_its_mixed_branch(harness):
    run, _ = harness
    prefix = run(_job("P", depth=6, pe="nope"))
    for invalid in (
        _job("B", prefix, fmt="H", depth=6, pe="nope"),
        _job("A", prefix, depth=6, pe="rope"),
        _job("A", prefix, depth=4, pe="nope"),
        dict(_job("A", prefix, depth=6, pe="nope"), warm_steps=1),
    ):
        with pytest.raises(ValueError):
            run(invalid)
    child = run(_job("A", prefix, depth=6, pe="nope"), log_every=8000, resume_every=16000)
    assert child["by_format"] == prefix["by_format"]


def test_rejects_unassigned_parent_schedule_before_any_update(harness):
    run, events = harness
    for attr in (
        dict(wd=0.1),
        dict(tau=23000),
        dict(mode="dynamic"),
        dict(order=True),
        dict(warm_steps=20000),
        dict(joint_steps=2000),
        dict(seed=2),
    ):
        with pytest.raises(ValueError):
            run(dict(_job("P"), **attr))
    assert events.starts == []
