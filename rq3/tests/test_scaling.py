"""Exercise allocation changes with real dispatch, journals and anonymous toy receipts."""

import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

from rq3 import __main__ as cli
from rq3 import controller, engine, models, scaling, workflow
from rq3.tests.test_engine import Pipe, request
from rq3.tests.test_gates_new import UUIDS
from rq3.tests.test_one_command import _invoke, case  # noqa: F401
from rq3.tests.test_upstream import hub  # noqa: F401


def _scale(work, target, monkeypatch):
    with monkeypatch.context() as sub:
        sub.setattr(
            sys, "argv", ["lab-rq3", "scale", "--workdir", str(work), "--gpus", str(target)]
        )
        cli.main()


@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("family", ("NVIDIA RTX 6000 Ada", "NVIDIA RTX A6000"))
def test_device_masks_and_physical_order(n, family, monkeypatch):
    ids = UUIDS[::-1][:n]
    cuda = NS(
        device_count=lambda: n,
        get_device_properties=lambda i: NS(name=family, total_memory=48 * 2**30, uuid=ids[i]),
    )
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda, version=NS(cuda="12")))
    for mask in (None, ["7", "5", "3", "1"][:n], ids):
        for tp in (1, 2):
            for rank in range(n // tp):
                if mask is None:
                    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
                else:
                    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(mask))
                assert controller._hardware()[1] == ids
                controller.configure_worker(rank, tp)
                expected = (mask or ["0", "1", "2", "3"])[rank * tp : (rank + 1) * tp]
                assert controller.os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(expected)
    for mask in ["1", ",".join(["1"] * n), ",".join([""] + ids[1:])]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        with pytest.raises(ValueError):
            controller._hardware()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(ids))
    ids[1] = ids[0]
    with pytest.raises(ValueError, match="UUID"):
        controller._hardware()


def test_only_supported_allocations():
    for n in (0, 1, 5):
        with pytest.raises(ValueError):
            workflow.device_family([("NVIDIA RTX A6000", 49000)] * n)
    plan = models.plan()
    assert plan["requests"] == dict(test=156400, calibration=6592, total=162992)
    assert [v["smoke_replicas"] for v in plan["gpu_layouts"].values()] == [13, 15, 26]
    assert [v["smoke_short_inputs"] for v in plan["gpu_layouts"].values()] == [104, 120, 208]


@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("tp", (1, 2))
def test_exact_38_pairs(n, tp):
    mapping = scaling.layout(n, tp)
    assert set(mapping) == set(range(n // tp))
    assert len(mapping) == 4 // tp
    rows = [
        request(
            (b, f, i), panel="extra", batch=b, fmt=f, first=workflow.first_format(b, 4 // tp, 4000)
        )
        for b in range(1, 39)
        for f in "AH"
        for i in range(100)
    ]
    original = engine.distribute(rows, 4 // tp)
    first = []
    for slot in set(mapping):
        local = [row for i, part in enumerate(original) if mapping[i] == slot for row in part]
        pairs = list(engine.units(local, 8))
        assert all(len(x) == 100 for x in pairs)
        assert all(
            a[0]["batch"] == b[0]["batch"] and a[0]["fmt"] != b[0]["fmt"]
            for a, b in zip(pairs[::2], pairs[1::2], strict=True)
        )
        order = [x[0]["fmt"] for x in pairs[::2]]
        assert all(a != b for a, b in zip(order, order[1:]))
        first.extend(order)
    assert Counter(first) == {"A": 19, "H": 19}


def test_pause_between_pairs_preserves_first_pair_and_retries(tmp_path):
    rows = [
        request(i, panel="extra", batch=i // 4 + 1, first="H", fmt="AH"[i % 2]) for i in range(8)
    ]
    path = tmp_path / "a.jsonl"
    pipe = Pipe(1)
    pipe.session = "first"
    assert (
        engine.execute(rows, path, pipe, width=1, pause=lambda: path.stat().st_size > 0) is False
    )
    assert not path.with_suffix(".pending").exists()
    log = path.read_bytes()
    scored = engine.collect(rows[:4], [path])
    assert sum(r["attempts"] for r in scored) == 6
    pipe.session = "next"
    engine.execute(rows, path, pipe, width=1)
    assert path.read_bytes().startswith(log)
    scores = engine.collect(rows, [path])
    assert [r["session"] for r in scores] == ["first"] * 4 + ["next"] * 4


@pytest.mark.parametrize("n", [2, 3])
def test_complete_on_smaller_allocation(case, n):
    case.devices[:] = UUIDS[:n]
    _, tech = _invoke(case)
    assert tech["allocated_gpus"] == n
    assert len(tech["smoke"]["replicas"]) == {2: 13, 3: 15}[n]
    assert {slot for _, name, _, slot, _ in case.dispatches if name == "granite8-on"} == set(
        range(n)
    )
    assert all(
        slot == 0 for _, name, _, slot, _ in case.dispatches if not name.startswith("granite8")
    )
    assert all(v == 1 for k, v in case.calls.items() if isinstance(k, tuple))


def test_clean_2_to_3_to_4_resume(case, monkeypatch):
    case.devices[:] = UUIDS[:2]

    def request_more(rows):
        if rows[0]["split"] == "test":
            _scale(case.work, len(case.devices) + 1, monkeypatch)
            case.after_batch = None

    for n in [2, 3]:
        case.devices[:] = UUIDS[:n]
        case.after_batch = request_more
        status, tech = _invoke(case, 75)
        assert status["stage"] == "evaluate" and status["failure"] is None
        assert tech["requested_gpus"] == n + 1
        assert not list((case.work / "study").glob("*.pending"))
        if n == 2:
            cal = (case.work / "study/calibration.json").read_bytes()
            downloads = len(case.urls)
    case.devices[:] = UUIDS
    _, tech = _invoke(case)
    assert len(tech["smoke"]["replicas"]) == 26
    assert case.calls["smoke"] == 33
    assert len(case.urls) == downloads
    assert cal == (case.work / "study/calibration.json").read_bytes()
    assert all(v == 1 for k, v in case.calls.items() if isinstance(k, tuple))
    assert {limits for _, _, limits, _, _ in case.dispatches} == {(2, 2), (3, 3), (4, 4)}


def test_in_allocation_resize_and_reset(case, monkeypatch):
    targets = iter((2, 3, "auto"))

    def resize(rows):
        target = next(targets, None)
        if target:
            _scale(case.work, target, monkeypatch)

    case.after_batch = resize
    _invoke(case)
    assert {limits for _, _, limits, _, _ in case.dispatches} == {(2, 4), (3, 4), (4, 4)}
    assert not (case.work / "gpu-target.json").exists()
    assert case.calls["smoke"] == 11
    assert all(v == 1 for k, v in case.calls.items() if isinstance(k, tuple))
    with pytest.raises(ValueError, match="complete"):
        scaling.request(case.work, 2)


def test_failed_new_allocation_does_not_continue(case):
    case.devices[:] = UUIDS[:2]
    case.failure = "evaluate"
    _invoke(case, 130)
    previous = case.launched[:]
    case.devices[:] = UUIDS[1:3]
    case.failure = "smoke"
    status, _ = _invoke(case, 3)
    assert status["stage"] == "smoke" and previous == case.launched
    assert case.calls["smoke"] == 22
    with pytest.raises(ValueError):
        scaling.request(case.work.parent, 3)


def _handover_worker(path, role):
    import time

    if role == "pause":
        raise SystemExit(scaling.HANDOVER)
    time.sleep(0.15)
    path.write_text("committed")


def test_planned_handover_waits_for_spawned_peer(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "_worker", _handover_worker)
    finished = tmp_path / "peer"
    assert controller._spawn([(finished, "pause"), (finished, "finish")], target=_handover_worker)
    assert finished.read_text() == "committed"
