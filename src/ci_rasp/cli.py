"""One auditable entry point. A plain invocation only describes the study."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
import sys
import zipfile

from .matrix import describe
from .policy import ROOT, release_id, study
from .rq1 import demo
from .storage import read, sha


def display(data):
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def doctor(args):
    versions = {}
    for pkg in ["numpy", "torch", "pytest", "transformers"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    data = dict(
        python=platform.python_version(),
        platform=platform.system(),
        packages=versions,
        release=release_id(),
        free_gib=shutil.disk_usage(ROOT).free // 2**30,
        checks=demo(),
    )
    if args.gpu:
        import torch

        data["cuda"] = torch.version.cuda
        data["visible_devices"] = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "memory_MiB": torch.cuda.get_device_properties(i).total_memory // 2**20,
            }
            for i in range(torch.cuda.device_count())
        ]
    display(data)


def plan(args):
    cfg = study()
    display(
        dict(
            release=release_id(),
            status=cfg["status"],
            switches={k: v for k, v in cfg.items() if k.startswith("allow_") or k == "frozen"},
            rq1=demo()["directions"],
            rq2=describe(),
            planned_counts=cfg["data"],
            rq3_settings=len(read(ROOT / "configs/rq3_matrix.json")["models"]),
        )
    )


def status(args):
    root = args.source
    meta = read(root / "identity.json")
    files = list(root.glob("runs/*/job.json"))
    complete = root / "complete.json"
    running = []
    for p in files:
        if not (p.parent / "done.json").exists():
            progress = p.parent / "resume.json"
            state = read(progress) if progress.exists() else {}
            running.append(
                dict(job=p.parent.name, stage=state.get("stage"), durable_step=state.get("step"))
            )
    display(
        dict(
            run=meta["run_id"],
            stage=meta["stage"],
            finished=len(files) - len(running),
            incomplete=running,
            receipt=sha(complete) if complete.is_file() else None,
        )
    )


def bundle(args):
    """Package the aggregate reports for a completed RQ2 phase."""
    from .study import upstream

    root = args.source.resolve()
    stage = read(root / "identity.json")["stage"]
    allow = {
        "development": ["W-selection.json", "V-review.json", "warm.csv", "controls.json"],
        "confirmation": ["warm.csv", "controls.json"],
        "score": [
            "summary/" + k for k in ["curves.csv", "README.md", "primary.json", "secondary.json"]
        ],
    }
    if stage not in allow:
        raise ValueError("Bundle supports RQ2 only")
    receipt = upstream(root, stage)
    records = {k: receipt["files"][k] for k in allow[stage]}
    if args.output.resolve().is_relative_to(ROOT):
        raise ValueError("Place the return archive outside the source tree")
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED) as z:
        for name in records:
            z.write(root / name, name)
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in records.items()))
        z.writestr("receipt.txt", sha(root / "complete.json") + "\n")
    print(args.output, sha(args.output))


def main(argv=None):
    from . import evaluation
    from .study import train
    from .round1 import launch
    from .rq3.cli import register

    parser = argparse.ArgumentParser(prog="ci-rasp", description=__doc__)
    subs = parser.add_subparsers(dest="cmd")
    parser.set_defaults(func=plan)
    subs.add_parser("plan", help="Show the design and safety switches").set_defaults(func=plan)
    d = subs.add_parser("doctor", help="Inspect the local environment and run reference checks")
    d.add_argument(
        "--gpu", action="store_true", help="Also inspect CUDA devices in the current allocation"
    )
    d.set_defaults(func=doctor)
    subs.add_parser(
        "rq1", help="Check eight representations on a hand-authored example"
    ).set_defaults(func=lambda a: display(demo()))
    first = subs.add_parser("round1", help="Lab GPU preflight, W, V and review bundle")
    first.add_argument("--workdir", required=True, type=Path)
    first.add_argument(
        "--approve-development",
        required=True,
        action="store_true",
        help="Run the development-only handoff on a four-GPU lab allocation",
    )
    first.set_defaults(func=launch)
    for name, fn in [
        ("run", train),
        ("evaluate", evaluation.run),
        ("llm-bank", evaluation.llm_bank),
    ]:
        p = subs.add_parser(
            name,
            help={
                "run": "RQ2 training phase",
                "evaluate": "Independent scoring of completed RQ2 jobs",
                "llm-bank": "Prepare the isolated RQ3 tree panels",
            }[name],
        )
        p.add_argument("--approval", type=Path, required=True)
        p.add_argument("--workdir", type=Path, required=True)
        p.add_argument("--source", type=Path, required=name != "run")
        if name == "run":
            p.add_argument("--stage", choices=["development", "confirmation"], required=True)
        if name != "llm-bank":
            p.add_argument("--gpus", type=int, choices=range(1, 5), default=4)
        p.set_defaults(func=fn)
    for name, fn in [("status", status), ("bundle", bundle)]:
        p = subs.add_parser(
            name,
            help=(
                "Inspect durable progress" if name == "status" else "Package aggregate RQ2 reports"
            ),
        )
        p.add_argument("source", type=Path)
        if name == "bundle":
            p.add_argument("--output", required=True, type=Path)
        p.set_defaults(func=fn)
    register(subs)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        print(f"Stopped. {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
