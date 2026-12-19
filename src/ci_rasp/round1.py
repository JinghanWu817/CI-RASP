"""Offline and four-GPU acceptance before the first training assignment."""

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np

from . import study as controller
from .policy import ROOT, release_id, study
from .rq2.preflight import run_checks
from .storage import identity

PIN = ROOT / "scripts" / "rq2.sha256"


def _check_release(release):
    config = study()
    if not (
        config["status"] == "rq2-frozen"
        and config["formal_stages"] == ["P", "A", "B"]
        and config["allow_data_generation"] is True
        and config["allow_training"] is True
        and config["allow_test_access"] is True
        and config["allow_inference"] is False
        and config["frozen"] is True
    ):
        raise PermissionError("RQ2 release is not enabled for training and scoring")
    if release != release_id() or release != PIN.read_text().strip():
        raise PermissionError("Use the original frozen RQ2 checkout and release fingerprint")


def _test_count(report):
    cases = ElementTree.parse(report).findall(".//testcase")
    if not cases or any(
        case.find(key) is not None for case in cases for key in ("skipped", "error", "failure")
    ):
        raise RuntimeError("Offline tests were empty, skipped or unsuccessful")
    suites = {part for case in cases for part in case.get("classname", "").split(".")}
    expected = {p.stem for p in (ROOT / "tests").glob("test_*.py")}
    if not expected.issubset(suites):
        raise RuntimeError(f"Missing test modules: {sorted(expected - suites)}")
    return len(cases)


def _offline(folder):
    if sys.version_info < (3, 11) or platform.system() != "Linux":
        raise RuntimeError("Use the lab Linux host with Python 3.11+")
    free = shutil.disk_usage(folder).free
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        CUDA_VISIBLE_DEVICES="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("PYTEST_PLUGINS", None)
    with TemporaryDirectory(dir=folder) as tmp:
        report = Path(tmp) / "offline.xml"
        env["PYTEST_ADDOPTS"] = shlex.join(["--junitxml", str(report)])
        subprocess.run(["./lab", "check"], cwd=ROOT, env=env, check=True)
        tests = _test_count(report)
    # This command reads a local JSON plan only and uses no model, service or test bank.
    plan = json.loads(subprocess.check_output(["./lab", "rq3", "plan"], cwd=ROOT, env=env))
    if (len(plan["models"]), plan["core_calls"], plan["public_max"]) != (11, 105600, 24420):
        raise RuntimeError("Unexpected offline RQ3 plan")
    import torch

    for lib, version, lower, upper in (
        ("NumPy", np.__version__, (1, 26), (3, 0)),
        ("PyTorch", torch.__version__, (2, 5), (3, 0)),
    ):
        if not lower <= tuple(map(int, version.split(".")[:2])) < upper:
            raise RuntimeError(f"Unsupported {lib} version {version}")
    return dict(
        passed=True,
        tests=tests,
        skipped=0,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        free_gib=free // 2**30,
    )


def preflight(folder, report, mark):
    mark("offline")
    report["offline"] = _offline(folder)
    if report["offline"]["passed"] is not True:
        raise RuntimeError("Incomplete offline checks")
    mark("gpu")
    gpus = controller.devices(4)
    gpu = run_checks(gpus, folder)
    if (
        gpu["passed"] is not True
        or gpu["tf32"] is not False
        or [d["device"] for d in gpu["devices"]] != gpus
    ):
        raise RuntimeError("Incomplete GPU checks")
    report["gpu"] = gpu
    versions = {k: report["offline"][k] for k in ("python", "numpy", "torch")}
    versions.update({k: gpu[k] for k in ("cuda", "model", "driver", "compute_capability")})
    identity(folder / "environment.json", versions)
    return gpus
