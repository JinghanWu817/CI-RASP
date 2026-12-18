"""Exercise the worker's real schedule and checkpoint I/O with counters only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from ci_rasp.rq2 import worker
from ci_rasp.rq2.persistence import load, write_json
from ci_rasp.scoring import frames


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


def _evaluate(net, bank, *, binding_only=False, detailed=False, limit=None):
    t = net.base.value
    rows = {}
    for fmt in bank.fmts:
        if binding_only:
            # D_W passes on frames 2 and 3. D_V fails on frame 3 only.
            hits = 7920
            if bank.name == "dw" and fmt == "N":
                hits = 7599 if t == 1000 else 7600
            elif bank.name == "dv" and t == 3000 and fmt == "N":
                hits = 7360
            elif bank.name == "probe":
                hits = 8000
            rows[fmt] = dict(views=1000, questions=8000, hits=hits, bind=hits / 8000)
        else:
            rows[fmt] = dict(J=0.5, bind=0.87)
            if detailed:
                rows[fmt].update(tree_j=[], endpoint_hits=[], pred=[])
    return rows


def _job(phase, fmt="N", tau=3000, joint=2000):
    mixed = fmt == "mix"
    return dict(
        signature="test",
        id=f"{phase}01-L4-rope-{fmt}",
        phase=phase,
        seed=9001,
        block=0,
        depth=4,
        pe="rope",
        wd=0.3,
        fmt=fmt,
        order=phase != "P",
        tau=tau,
        mode="dynamic" if mixed and phase != "P" else "fixed",
        warm_steps=24000 if mixed and phase != "P" else tau,
        joint_steps=joint,
    )


@pytest.fixture
def harness(monkeypatch, tmp_path):
    events = SimpleNamespace(stop=None, steps={}, starts=[])
    sets = {
        name: name for name in ("train", "alternate", "dv", "dw", "probe", "dev", "dev4", "fresh")
    }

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
    monkeypatch.setattr(worker, "print", lambda *args, **kwargs: None, raising=False)

    def run(job, warm_only=False, **settings):
        return worker.run_job(
            job, sets, tmp_path / job["id"], "cpu", settings, warm_only=warm_only
        )

    return run, events


def test_v_fixed_prefix_and_interrupted_joint_resume(harness, tmp_path):
    run, events = harness
    job = _job("V", "JI", tau=18000)
    out = tmp_path / job["id"]
    events.stop = (True, 13001)
    with pytest.raises(InterruptedError):
        run(job, warm_only=True)
    events.stop = None
    warm = run(job, warm_only=True)
    assert warm["first_pass"] == 2000 and warm["gate_step"] == 18000
    assert warm["joint_steps"] == 0 and not (out / "frames").exists()
    assert events.steps[True, 12000] == pytest.approx(3e-4)
    assert events.steps[True, 18000] == pytest.approx((3e-4 + 3e-5) / 2)
    assert warm["token_totals"] == {"1": 18000 * 64 * 3, "2": 0}
    write_json(out / "warm-done.json", dict(signature="wrong", stats=warm))
    with pytest.raises(ValueError):
        run(job)
    write_json(out / "warm-done.json", dict(signature=job["signature"], stats=warm))
    events.stop = (False, 1001)
    with pytest.raises(InterruptedError):
        run(job)
    events.stop = None
    result = run(job)
    assert events.starts == [(True, 0), (False, 18000)]
    assert load(out / "snapshots/000000.pt")["model"] == load(out / "stage1.pt")["model"]
    assert load(out / "snapshots/002000.pt")["model"] == {"value": 20000}
    assert result["stage1_sha256"] == warm["stage1_sha256"]
    assert result["token_totals"] == {"1": 18000 * 64 * 3, "2": 2000 * 64 * 4}
    assert result["padding_totals"] == {"1": 18000 * 64 * 2, "2": 2000 * 64}


def test_v_dynamic_switch_uses_dw_even_if_dv_disagrees(harness, tmp_path):
    run, _ = harness
    job = _job("V", "mix", tau=18000)
    warm = run(job, warm_only=True)
    assert warm["gate_step"] == 3000 and warm["gate_min"] == 0.95
    gates = tmp_path / job["id"] / "gates"
    assert len(list(gates.glob("*.json"))) == 3
    record = json.loads((gates / "003000.json").read_text())
    assert record["formats"]["N"]["hits"] == 7600
    assert record["dv"]["N"]["hits"] == 7360


def test_b_below_gate_still_gets_all_frames_and_retention(harness, tmp_path):
    run, events = harness
    job = _job("B", joint=128000)
    result = run(job, resume_every=16000, log_every=8000)
    assert result["gate_status"] == "BELOW_GATE_FIXED"
    assert result["first_pass"] == 2000 and result["gate_step"] == 3000
    assert result["train_gap"] == pytest.approx(0.08)
    assert result["final_bind"] == {"N": 0.87}
    assert events.steps[False, 128000] == pytest.approx(3e-5)
    assert result["retention"] == {
        str(t): 0.99 if t else 0.92 for t in (0, 2000, 4000, 8000, 16000, 112000, 120000, 128000)
    }
    folder = tmp_path / job["id"] / "snapshots"
    assert sorted(int(p.stem) for p in folder.glob("*.pt")) == frames()


def test_c_starts_from_parent_and_reports_its_own_format(harness, tmp_path):
    run, events = harness
    parent = _job("P", "mix", joint=0)
    prefix = run(parent)
    child = dict(
        _job("C"),
        mode="fork",
        warm_steps=0,
        parent_id=parent["id"],
        parent_sha256=prefix["stage1_sha256"],
    )
    result = run(child)
    assert events.starts == [(True, 0), (False, 3000)]
    assert result["parent_sha256"] == result["stage1_sha256"] == prefix["stage1_sha256"]
    assert result["gate_rates"] == {"N": 0.92}
    assert result["gate_status"] == "BELOW_GATE_FIXED"
    assert result["token_totals"]["1"] == prefix["token_totals"]["1"]


@pytest.mark.parametrize("phase, expected", [("W", 7600), ("VP", 7360)])
def test_parent_traces_run_to_24k_on_separate_panels(harness, tmp_path, phase, expected):
    run, _ = harness
    job = dict(_job(phase, "mix", joint=0), mode="trace", order=False)
    if phase == "W":
        del job["tau"]
    result = run(job)
    out = tmp_path / job["id"]
    assert result["gate_step"] == 24000 and result["gate_status"] == "TRACE_24K"
    assert len(list((out / "gates").glob("*.json"))) == 24
    assert not (out / "frames").exists()
    record = json.loads((out / "gates/003000.json").read_text())
    assert record["formats"]["N"]["hits"] == expected
    assert record["probe"]["N"]["hits"] == 8000 and "dv" not in record
