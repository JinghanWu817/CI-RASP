"""CPU-only checks for the GPU preflight contract. CUDA and GPU workers are mocked."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ci_rasp.formats import encode
from ci_rasp.rq2 import preflight


GPUS = [f"cuda:{i}" for i in range(4)]


def _torch():
    cuda = MagicMock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 4
    cuda.get_device_properties.return_value = SimpleNamespace(
        name="NVIDIA RTX 6000 Ada Generation", total_memory=45 * 2**30
    )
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
    torch.cuda.get_device_properties.return_value.name = "NVIDIA RTX A6000"
    with pytest.raises(RuntimeError, match="cuda:0"):
        preflight._validate_host(torch, GPUS)
    torch.cuda.is_available.return_value = False
    with pytest.raises(RuntimeError, match="CUDA"):
        preflight._validate_host(torch, GPUS)


def test_gradient_checks():
    preflight._validate_metrics(dict(binding=0.8, grad_norm=0.01))
    for bad in (
        dict(grad_norm=0),
        dict(grad_norm=1, ci=float("nan")),
        dict(grad_norm=float("inf")),
    ):
        with pytest.raises(FloatingPointError):
            preflight._validate_metrics(bad)


@patch.object(preflight.platform, "system", return_value="Linux")
@patch.object(preflight, "ProcessPoolExecutor")
def test_all_cards_required(pool, _, tmp_path):
    futures = {g: MagicMock() for g in GPUS}
    for g, future in futures.items():
        future.result.return_value = {"device": g}
    pool.return_value.__enter__.return_value.submit.side_effect = lambda fn, d, root: futures[d]
    with patch.dict("sys.modules", torch=_torch()):
        result = preflight.run_checks(GPUS, tmp_path)
        assert [r["device"] for r in json.loads(json.dumps(result))["devices"]] == GPUS
        futures["cuda:3"].result.side_effect = RuntimeError("OOM")
        with pytest.raises(RuntimeError, match="cuda:3: OOM"):
            preflight.run_checks(GPUS, tmp_path)
