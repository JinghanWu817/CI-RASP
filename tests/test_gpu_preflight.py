"""CPU-only checks for the GPU preflight contract. CUDA and GPU workers are mocked."""

import json
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from ci_rasp.formats import encode
from ci_rasp.rq2 import preflight


GPUS = [f"cuda:{i}" for i in range(4)]


def _torch(name="NVIDIA RTX 6000 Ada Generation", minor=9):
    cuda = MagicMock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 4
    cuda.cards = {
        d: SimpleNamespace(
            name=name, total_memory=45 * 2**30, major=8, minor=minor, uuid=UUID(int=i)
        )
        for i, d in enumerate(GPUS, 1)
    }
    cuda.get_device_properties.side_effect = cuda.cards.__getitem__
    return SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="fixture"), __version__="mock")


def test_ji_fixture():
    view = preflight._fixture()
    assert len(encode(view, "JI")[0]) == 874
    assert sum(view.y) == 4 and sum(i < j for i, j in zip(view.s, view.t)) == 2


@patch.object(preflight.platform, "system", return_value="Linux")
def test_host_requirements(_):
    torch = _torch()
    torch.cuda.device_count.return_value = 8
    preflight._validate_host(torch, GPUS)
    assert [entry.args[0] for entry in torch.cuda.get_device_properties.call_args_list] == GPUS
    torch.cuda.device_count.return_value = 4
    with pytest.raises(RuntimeError, match="four assigned"):
        preflight._validate_host(torch, [GPUS[0]] * 4)
    torch.cuda.device_count.return_value = 3
    with pytest.raises(RuntimeError, match="four assigned"):
        preflight._validate_host(torch, GPUS)
    torch.cuda.is_available.return_value = False
    with pytest.raises(RuntimeError, match="CUDA"):
        preflight._validate_host(torch, GPUS)


@patch.object(preflight.platform, "system", return_value="Darwin")
def test_rejects_non_linux(_):
    with pytest.raises(RuntimeError, match="Linux"):
        preflight._validate_host(_torch(), GPUS)


@pytest.mark.parametrize(
    "name,minor,expected",
    [
        ("NVIDIA RTX 6000 Ada Generation", 9, "RTX 6000 Ada"),
        ("RTX 6000 ADA", 9, "RTX 6000 Ada"),
        ("  NVIDIA  RTX A6000 ", 6, "RTX A6000"),
    ],
)
@patch.object(preflight.platform, "system", return_value="Linux")
def test_homogeneous_models(_, name, minor, expected):
    torch = _torch(name, minor)
    torch.cuda.cards["cuda:0"].total_memory = 48 * 2**30
    model, capability = preflight._validate_host(torch, GPUS)
    assert (model, capability) == (expected, f"8.{minor}")


@pytest.mark.parametrize(
    "change",
    [
        dict(name="Quadro RTX 6000", major=7, minor=5, total_memory=24 * 2**30),
        dict(name="NVIDIA RTX 6000"),
        dict(name="NVIDIA RTX 6000 Ada Generation vGPU"),
        dict(name="NVIDIA RTX A6000", minor=6),
        dict(minor=6),
        dict(total_memory=44 * 2**30 - 1),
        dict(total_memory=96 * 2**30),
        dict(uuid=None),
        dict(uuid=UUID(int=0)),
        dict(uuid=UUID(int=1)),
    ],
)
@patch.object(preflight.platform, "system", return_value="Linux")
def test_rejects_misassigned_card(_, change):
    torch = _torch()
    vars(torch.cuda.cards["cuda:3"]).update(change)
    with pytest.raises(RuntimeError, match="cuda:3"):
        preflight._validate_host(torch, GPUS)


@patch.object(preflight.Path, "read_text", return_value="550.54.15\n")
def test_driver_version_from_kernel(_):
    assert preflight._driver_version() == "550.54.15"


@patch.object(preflight.Path, "read_text", side_effect=FileNotFoundError)
@patch.object(subprocess, "check_output")
def test_driver_version_fallback(smi, _):
    smi.return_value = "550.54.15\n" * 4
    assert preflight._driver_version() == "550.54.15"
    for output in ("", "N/A", "550.54\n560.54\n"):
        smi.return_value = output
        with pytest.raises(RuntimeError, match="driver"):
            preflight._driver_version()
    smi.side_effect = FileNotFoundError
    with pytest.raises(RuntimeError, match="driver"):
        preflight._driver_version()


def test_gradient_checks():
    preflight._validate_metrics(dict(binding=0.8, grad_norm=0.01))
    for bad in (
        dict(grad_norm=0),
        dict(grad_norm=1, ci=float("nan")),
        dict(grad_norm=float("inf")),
    ):
        with pytest.raises(FloatingPointError):
            preflight._validate_metrics(bad)


def test_synthetic_multistep_profile(monkeypatch, tmp_path):
    """Use the CPU decoder and a hand-built tree. Only CUDA accounting is simulated."""
    torch = pytest.importorskip("torch")
    from ci_rasp.rq2 import worker

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 20 * 2**20)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 32 * 2**20)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = preflight._profile(
            "cpu", 2, "rope", ("JI",), worker.Settings(microbatch=8), tmp_path
        )
    finally:
        torch.set_num_threads(threads)
    assert report["warm"]["steps"] == report["joint"]["steps"] == 3
    assert report["peak_mib"] == 20 and report["peak_reserved_mib"] == 32
    assert report["checkpoint_verified"] and report["ji_slots"] == 874
    assert not list(tmp_path.iterdir())


def test_each_device_checks_ji_extremes_and_reserved_memory(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from ci_rasp.rq2 import worker

    torch = _torch()
    torch.backends = MagicMock()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads = lambda n: None
    torch.cuda.mem_get_info.return_value = (5 * 2**30, 45 * 2**30)
    monkeypatch.setattr(worker, "_configure", lambda device: None)
    monkeypatch.setattr(preflight, "_binding_guard", lambda device, scratch, wd: {"wd": wd})

    def profile(device, depth, pe, formats, cfg, scratch):
        return dict(
            depth=depth,
            pe=pe,
            fmt="JI" if formats == ("JI",) else "mix",
            peak_mib=2048,
            peak_reserved_mib=4096 if depth == 6 and formats == ("JI",) else 3072,
        )

    monkeypatch.setattr(preflight, "_profile", profile)
    with patch.dict("sys.modules", torch=torch):
        result = preflight._check_device("cuda:0", tmp_path)
        actual = {(p["depth"], p["pe"], p["fmt"]) for p in result["profiles"]}
        assert actual >= {
            (6, "nope", "mix"),
            (6, "rope", "mix"),
            (2, "rope", "JI"),
            (4, "rope", "JI"),
            (6, "rope", "JI"),
        }
        assert result["peak_reserved_mib"] == 4096
        torch.cuda.mem_get_info.return_value = (5 * 2**30 - 1, 45 * 2**30)
        with pytest.raises(RuntimeError, match="headroom"):
            preflight._check_device("cuda:0", tmp_path)


@patch.object(preflight.platform, "system", return_value="Linux")
@patch.object(preflight.Path, "read_text", return_value="550.54.15\n")
@patch.object(preflight, "ProcessPoolExecutor")
def test_all_cards_required(pool, _version, _, tmp_path):
    futures = {g: MagicMock() for g in GPUS}
    for g, future in futures.items():
        future.result.return_value = {"device": g}
    pool.return_value.__enter__.return_value.submit.side_effect = lambda fn, d, root: futures[d]
    with patch.dict("sys.modules", torch=_torch()):
        result = preflight.run_checks(GPUS, tmp_path)
        assert result["model"] == "RTX 6000 Ada"
        assert result["compute_capability"] == "8.9"
        assert result["driver"] == "550.54.15"
        assert "uuid" not in json.dumps(result).lower()
        assert [r["device"] for r in json.loads(json.dumps(result))["devices"]] == GPUS
        futures["cuda:3"].result.side_effect = RuntimeError("OOM")
        with pytest.raises(RuntimeError, match="cuda:3: OOM"):
            preflight.run_checks(GPUS, tmp_path)
