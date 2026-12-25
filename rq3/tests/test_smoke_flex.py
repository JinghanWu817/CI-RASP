"""CPU checks for physical GPU layouts and resuming the 32k capacity probe."""

import pytest

from rq3 import models, smoke
from rq3.tests.test_gates_new import UUIDS, fake_launch


@pytest.fixture
def allocation(monkeypatch, tmp_path):
    devices = UUIDS[:2]
    registry = {
        k: dict(path=str(tmp_path / k), sha256=smoke.sha(k), width=8) for k in models.CHECKPOINTS
    }
    monkeypatch.setattr(smoke, "check_registry", lambda data: None)
    monkeypatch.setattr(smoke, "_hardware", lambda: (dict(family="Ada", cuda="12.9"), devices))
    monkeypatch.setattr(smoke, "versions", lambda: {"test": True})
    monkeypatch.setattr(smoke, "fingerprint", lambda: "smoke-fixture")
    monkeypatch.setattr(smoke, "_spawn", fake_launch)
    return devices, registry


@pytest.mark.parametrize("n,expected", [(2, 13), (3, 15), (4, 26)])
def test_all_physical_replicas_checked(allocation, tmp_path, n, expected):
    devices, registry = allocation
    devices[:] = UUIDS[:n]
    work = tmp_path / "probe"
    report = smoke.run_auto(work, registry)
    assert report["decision"] == "PASS"
    assert len(report["replicas"]) == len(report["files"]["files"]) == expected
    assert sum(r["verified_inputs"] for r in report["replicas"].values()) == 8 * expected
    for name, setting in models.SETTINGS.items():
        rows = [r for r in report["replicas"].values() if r["name"] == name]
        assert len(rows) == n // setting.tp
        used = [u for r in rows for u in r["uuid"]]
        assert used == devices[: (n // setting.tp) * setting.tp]
    assert smoke.run_auto(work, registry) == report
    report["replicas"].pop(f"granite8-on-{n - 1}.json")
    assert smoke.decision(report)["decision"] == "REVIEW"


def test_old_grid_cannot_authorize_a_new_allocation(allocation, tmp_path):
    devices, registry = allocation
    work = tmp_path / "probe"
    smoke.run_auto(work, registry)
    devices[:] = UUIDS
    with pytest.raises(smoke.IntegrityError):
        smoke.run_auto(work, registry)


@pytest.mark.parametrize("n", [2, 3])
def test_changed_capacity_file_rejected_on_resume(allocation, tmp_path, n):
    devices, registry = allocation
    devices[:] = UUIDS[:n]
    work = tmp_path / "probe"
    report = smoke.run_auto(work, registry)
    file = next(p for p in report["files"]["files"] if p.endswith(f"granite8-on-{n-1}.json"))
    (work / file).write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        smoke.run_auto(work, registry)


def test_interrupted_grid_rechecks_entire_new_layout(allocation, monkeypatch, tmp_path):
    devices, registry = allocation
    work = tmp_path / "probe"
    calls = []

    def launch(commands, target):
        fake_launch(commands, target)
        calls.extend(commands)

    def interrupted(commands, target):
        launch(commands[:1], target)
        raise KeyboardInterrupt

    monkeypatch.setattr(smoke, "_spawn", interrupted)
    with pytest.raises(KeyboardInterrupt):
        smoke.run_auto(work, registry)
    devices[:] = UUIDS[:3]
    monkeypatch.setattr(smoke, "_spawn", launch)
    report = smoke.run_auto(work, registry)
    assert report["decision"] == "PASS"
    assert len(calls) == 1 + 15
    assert calls[0][0] != calls[1][0]
    assert calls[0][1:3] == calls[1][1:3]


def test_revalidation_retains_selected_widths(allocation, tmp_path):
    _, registry = allocation
    widths = dict.fromkeys(models.CHECKPOINTS, 8)
    widths["granite8"] = 2
    work = tmp_path / "probe"
    report = smoke.run_auto(work, registry, fixed_widths=widths)
    assert report["decision"] == "PASS"
    assert report["effective_widths"] == widths
    assert report["widths"]["granite8"] == 8
    assert smoke.run_auto(work, registry, fixed_widths=widths) == report
    with pytest.raises(smoke.IntegrityError):
        smoke.run_auto(work, registry, fixed_widths=dict(widths, granite8=4))


def test_revalidation_fails_without_trying_smaller_width(allocation, tmp_path, monkeypatch):
    _, registry = allocation
    tried = []

    def fail_trial(folder, setting, uuids, model):
        tried.append(model["width"])
        return None

    monkeypatch.setattr(smoke, "_trial", fail_trial)
    widths = dict.fromkeys(models.CHECKPOINTS, 4)
    with pytest.raises(RuntimeError, match="fixed"):
        smoke.run_auto(tmp_path / "probe", registry, fixed_widths=widths)
    assert tried == [4]
