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
    roster = describe(("W", "V", "VP", "A", "B", "P", "C"))
    display(
        dict(
            release=release_id(),
            status=cfg["status"],
            switches={k: v for k, v in cfg.items() if k.startswith("allow_") or k == "frozen"},
            rq1=demo()["directions"],
            rq2=roster,
            automatic_stages=["W", "V-warm", "VP", "V-joint"] if cfg["frozen"] else [],
            after_review=dict(omit=["A", "B", "score"], include=["A", "B", "P", "C", "score"]),
            binding=cfg["binding_design"],
            optional_c=dict(
                parents=roster["P"]["tasks"], branches=roster["C"]["tasks"], automatic=False
            ),
            promotion=cfg["promotion"],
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
            name: len(list((root / folder / "runs").glob(name + "[0-9]*/done.json")))
            for folder, phases in [("rq2-dev", ("W", "V", "VP")), ("rq2-main", "ABPC")]
            for name in phases
        }
        data["finished"]["V-warm"] = len(
            list((root / "rq2-dev/runs").glob("V[0-9]*/warm-done.json"))
        )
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
        "development": ["W-selection.json", "V-review.json", "warm.csv", "controls.json"],
        "confirmation": ["warm.csv", "controls.json"],
        "score": [
            "summary/" + k for k in ["curves.csv", "README.md", "primary.json", "secondary.json"]
        ],
    }
    if stage not in allow:
        raise ValueError("Bundle supports RQ2 only")
    receipt = upstream(root, stage)
    if stage == "development" and "tau" in receipt:
        allow[stage].append("V-warm.json")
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
        "rq2", help="Run approved W/V, review C, then train and score the chosen roster"
    )
    full.add_argument("--workdir", required=True, type=Path)
    scope = full.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--approve-development",
        action="store_true",
        help="Run preflight and W/V only. Return the review bundle and stop.",
    )
    scope.add_argument(
        "--approve-rq2",
        action="store_true",
        help="Full RQ2 allocation, subject to the recorded W/V and C decisions",
    )
    full.add_argument(
        "--c-decision",
        choices=("include", "omit"),
        help="Record the optional C choice after the W/V review",
    )
    full.set_defaults(func=launch_rq2)
    first = subs.add_parser("round1", help="Development-only W/V without promotion")
    first.add_argument("--workdir", required=True, type=Path)
    first.add_argument(
        "--approve-development",
        required=True,
        action="store_true",
        help="Run only W and V, then stop",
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
                "run": "Legacy development entry (use rq2 for confirmation)",
                "evaluate": "Legacy scoring entry (use rq2 for the frozen study)",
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
