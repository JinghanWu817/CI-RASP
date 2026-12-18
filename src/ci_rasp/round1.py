"""Shared preflight plus a development-only command that stops after V."""

from argparse import Namespace
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from xml.etree import ElementTree

import numpy as np

from . import study as controller
from .policy import ROOT, release_id, study
from .round_report import package
from .rq2.preflight import run_checks
from .storage import identity, read, sha, write

RUN_ID = "round1-wv"
PIN = ROOT / "scripts" / "rq2.sha256"


def _check_release(release):
    config = study()
    if not (
        config["status"] == "rq2-frozen"
        and config["formal_stages"] == ["A", "B"]
        and config["allow_data_generation"] is True
        and config["allow_training"] is True
        and config["allow_test_access"] is True
        and config["allow_inference"] is False
        and config["frozen"] is True
    ):
        raise PermissionError("Use the frozen RQ2 study settings")
    if release != release_id() or release != PIN.read_text().strip():
        raise PermissionError("Use the original frozen RQ2 checkout and release fingerprint")


def launch(args):
    """Record the operator's explicit W/V approval outside the checkout."""
    if args.approve_development is not True:
        raise PermissionError("Round one requires --approve-development")
    work = args.workdir.resolve()
    if not args.workdir.is_absolute() or work.is_relative_to(ROOT):
        raise ValueError("Choose an absolute, persistent workdir outside the checkout")
    approval = work / f".{RUN_ID}.approval.json"
    if approval.is_symlink() or (work / RUN_ID).is_symlink():
        raise ValueError("Choose a private workdir with no redirected run or approval")
    release = release_id()
    _check_release(release)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity(approval, dict(stage="development", approved=True, run_id=RUN_ID, release=release))
    controller.train(
        Namespace(stage="development", approval=approval, workdir=work, gpus=4, source=None)
    )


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
    saved = sum(p.stat().st_size for p in (folder / "runs").glob("*/**/*.pt"))
    if free < max(2 * 2**30, 48 * 2**30 - saved):
        raise RuntimeError("Reserve 48 GiB for development, with at least 2 GiB still free")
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


def _publish(folder, status, phase, reason=None):
    path = package(folder, status=status, phase=phase, reason=reason)
    print(
        f"{status} | {phase} | stopped for human review\n{path}\n{path}.sha256\nSHA256 {sha(path)}",
        flush=True,
    )
    return path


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
    identity(folder / "environment.json", dict(**versions, cuda=gpu["cuda"]))
    return gpus


def execute(args, approval, folder):
    """Called under the study controller lock, including on resume."""
    release = approval["release"]
    _check_release(release)
    if args.source or args.gpus != 4 or approval["stage"] != "development":
        raise ValueError("W/V requires one four-GPU allocation and no upstream run")
    if (folder / "complete.json").exists():
        receipt = controller.upstream(folder, "development")
        status = "REVIEW" if receipt["review_eligible"] else "REVIEW_INELIGIBLE"
        return _publish(folder, status, "review")

    start = monotonic()
    state = folder / "preflight.json"
    previous = read(state) if state.exists() else {}
    elapsed = previous.get("wall_seconds", 0)
    report = dict(release=release, attempt=previous.get("attempt", 0) + 1)

    def mark(phase):
        report.update(phase=phase, wall_seconds=elapsed + monotonic() - start)
        write(state, report)
        print(f"Round 1 | {phase}", flush=True)
        _check_release(release)

    try:
        gpus = preflight(folder, report, mark)
        controller._development(folder, approval, gpus, mark)
        mark("review")
        receipt = controller.upstream(folder, "development")
        status = "REVIEW" if receipt["review_eligible"] else "REVIEW_INELIGIBLE"
        return _publish(folder, status, "review")
    except (Exception, KeyboardInterrupt) as exc:
        # Exception text may contain host paths or private scheduler details.
        report["wall_seconds"] = elapsed + monotonic() - start
        reason = (
            "No W candidate qualified. V was skipped."
            if isinstance(exc, controller.WarmupFailed)
            else f"{report['phase']} stopped ({type(exc).__name__}). See the private job log."
        )
        try:
            write(state, report)
            _publish(folder, "STOPPED", report["phase"], reason)
        except Exception as error:
            print(f"Could not publish diagnostic archive: {error}", file=sys.stderr, flush=True)
        raise
