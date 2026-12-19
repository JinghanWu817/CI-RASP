"""One auditable entry point. A plain invocation only describes the study."""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
import sys
import zipfile

from .matrix import STAGES, describe, specs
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
    from .seal import checkpoints

    cfg = study()
    roster = describe()
    display(
        dict(
            release=release_id(),
            status=cfg["status"],
            switches={k: v for k, v in cfg.items() if k.startswith("allow_") or k == "frozen"},
            rq1=demo()["directions"],
            rq2=roster,
            formal_seeds=cfg["seeds"]["formal"],
            depths={s: sorted({j["depth"] for j in specs(s)}) for s in STAGES},
            automatic_stages=[
                "offline",
                "gpu",
                "banks",
                "P",
                "A+B",
                "checkpoint-audit",
                "score",
                "archive",
            ],
            hardware=["4 x RTX 6000 Ada 48 GB", "4 x RTX A6000 48 GB"],
            binding=cfg["binding_design"],
            snapshots=sum(len(checkpoints(j)) for s in ("A", "B") for j in specs(s)),
            planned_counts=cfg["data"],
            rq3_settings=len(read(ROOT / "configs/rq3_matrix.json")["models"]),
        )
    )


def status(args):
    root = args.source
    if (root / "rq2.json").is_file():
        progress = root / "progress.json"
        data = read(progress) if progress.is_file() else {"phase": "start"}
        data["finished"] = {
            name: len(list((root / "rq2-main/runs").glob(name + "[0-9]*/done.json")))
            for name in ("P", "A", "B")
        }
        from .rq2.diagnostics import estimate

        data["timing"] = estimate(root / "rq2-main")
        data["scored_frames"] = sum(1 for _ in (root / "rq2-score/scores").glob("*/*.digest"))
        display(data)
        return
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
    from .formal import launch as launch_rq2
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
    full = subs.add_parser(
        "rq2", help="Preflight, shared binding, mixed and single training, audit and score"
    )
    full.add_argument("--workdir", required=True, type=Path)
    full.add_argument(
        "--approve-rq2",
        action="store_true",
        required=True,
        help="Approve the entire released RQ2 study, including independent evaluation",
    )
    full.set_defaults(func=launch_rq2)
    bank = subs.add_parser("llm-bank", help="Prepare the isolated RQ3 panels")
    for option in ("--approval", "--workdir", "--source"):
        bank.add_argument(option, type=Path, required=True)
    bank.set_defaults(func=evaluation.llm_bank)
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
