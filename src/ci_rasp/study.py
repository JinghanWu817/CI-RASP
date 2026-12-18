"""Single-host GPU dispatch. Workers only touch their own job directories."""

from __future__ import annotations
from pathlib import Path
import time
from .policy import study, require_approval, ROOT
from .matrix import jobs
from .scoring import choose_warm, stability
from .storage import sha, read, write, verify, identity, exclusive, fingerprint
from .banks import load_banks, prepare


def devices(n):
    import torch

    if not 1 <= n <= 4 or torch.cuda.device_count() < n:
        raise ValueError("Request 1–4 visible CUDA GPUs, within your allocation")
    return [f"cuda:{i}" for i in range(n)]


def start(args, stage):
    a = require_approval(args.approval, stage)
    path = (Path(args.workdir).resolve() / a["run_id"]).resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Use a private working directory outside the source checkout")
    path.mkdir(parents=True, exist_ok=True)
    identity(
        path / "identity.json",
        dict(stage=stage, release=a["release"], run_id=a["run_id"], approval=fingerprint(a)),
    )
    return a, path


def upstream(path, stage):
    meta = read(path / "identity.json")
    if meta["stage"] != stage:
        raise ValueError("Wrong upstream phase")
    receipt = read(path / "complete.json")
    if receipt.get("identity") != fingerprint(meta):
        raise ValueError("Upstream receipt does not match the run")
    verify(path, receipt["files"])
    return receipt


def complete(folder, files, **details):
    write(
        folder / "complete.json",
        dict(
            identity=fingerprint(read(folder / "identity.json")),
            files={str(p.relative_to(folder)): sha(p) for p in files},
            **details,
        ),
    )


def _queues(work, devices):
    """Spread expensive cells first. Keep one long-lived process per device."""
    queues = [[] for _ in devices]
    costs = [0 for _ in devices]
    counts = [{} for _ in devices]

    def load(j):
        width = {"JI": 1.8, "MD": 0.6, "JF": 1.4}.get(j["fmt"], 1.0)
        # Mixed batches pad every slot to the longest format. The timing
        # estimate affects device assignment only, never updates or seeds.
        joint_cost = j["joint_steps"] * (j["depth"] - 1)
        if j["phase"] == "V" and j["fmt"] != "mix":
            joint_cost *= 0.5
        return width * (24000 + joint_cost)

    for job in sorted(work, key=load, reverse=True):
        # Among equal-cost queues, balance each cell across GPUs in paired blocks.
        cell = (job["depth"], job["pe"], job["fmt"], job["wd"])
        i = min(range(len(queues)), key=lambda n: (costs[n], counts[n].get(cell, 0)))
        counts[i][cell] = counts[i].get(cell, 0) + 1
        queues[i].append(job)
        costs[i] += load(job)
    return queues


def _worker(rank, fn, queues, devices, extra):
    fn(queues[rank], devices[rank], *extra)


def dispatch(fn, work, devices, *extra):
    # One failed rank stops its siblings. Each worker writes its own durable results.
    from torch.multiprocessing import spawn

    queues = _queues(work, devices)
    spawn(_worker, args=(fn, queues, devices, extra), nprocs=len(devices), join=True)


def _run(queue, device, folder, bankdir):
    import torch
    from .rq2.worker import run_job

    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    data = None
    for j in queue:
        out = folder / "runs" / j["id"]
        with exclusive(out / ".lock"):
            identity(out / "job.json", j)
            if (out / "done.json").exists():
                result = read(out / "done.json")
                if result["signature"] != j["signature"]:
                    raise ValueError("Mismatched completion")
                verify(out, result["snapshots"])
            else:
                if data is None:
                    data = load_banks(bankdir)
                print(f"{device} starting {j['id']}", flush=True)
                write(out / "started.json", {"unix": time.time(), "device": device})
                stats = run_job(j, data, out, device, study()["training"])
                paths = sorted((out / "snapshots").glob("*.pt")) + [out / "stage1.pt"]
                paths += [p.with_suffix(".sha256.json") for p in paths]
                if j["phase"] in ("W", "V"):
                    paths += sorted((out / "gates").glob("*.json"))
                    paths += sorted((out / "frames").glob("*.json"))
                if (
                    j["joint_steps"]
                    and not (out / "snapshots" / f"{j['joint_steps']:06d}.pt").is_file()
                ):
                    raise RuntimeError("Missing final decoder")
                result = dict(
                    signature=j["signature"],
                    stats=stats,
                    snapshots={str(p.relative_to(out)): sha(p) for p in paths},
                )
                write(out / "done.json", result)
                print(f"{device} finished {j['id']}", flush=True)


def _run_phase(folder, bankdir, a, gpus, phase, wd=None):
    tasks = list(jobs(phase, wd))
    banksum = sha(bankdir / "manifest.json")
    for j in tasks:
        if phase == "O":
            source = folder / "runs" / ("A" + j["id"][1:])
            path = source / "stage1.pt"
            if sha(path) != read(source / "done.json")["snapshots"]["stage1.pt"]:
                raise ValueError("Invalid paired warm start")
            j["warm_start"] = str(path)
            j["warm_sha256"] = sha(path)
        j["signature"] = fingerprint([j, banksum, a["release"]])
    identity(folder / (phase + "-jobs.json"), tasks)
    dispatch(_run, tasks, gpus, folder, bankdir)
    return [(j, read(folder / "runs" / j["id"] / "done.json")["stats"]) for j in tasks]


def _review_v(folder, rows):
    from .rq2.review import trajectory

    report = []
    for j, r in rows:
        end = j["joint_steps"]
        spacing = 4000 if j["fmt"] == "mix" else 2000
        root = folder / "runs" / j["id"] / "frames"
        grid = {
            t: read(root / f"{t:06d}.json") for t in range(end - 32000 + spacing, end + 1, spacing)
        }
        rates = {
            t: sum(m["J"] for m in f["fresh"].values()) / len(f["fresh"]) for t, f in grid.items()
        }
        tail = [grid[t] for t in (end - 16000, end - 8000, end)]
        retained = all(
            f["matched_full"] and min(m["bind"] for m in f["matched"].values()) >= 0.95
            for f in tail
        )
        report.append(
            dict(
                id=j["id"],
                cell=j["id"].split("-", 1)[1],
                retained=retained,
                gate=r["gate_status"] == "PASS",
                **stability(rates, end, spacing),
            )
        )

    def acceptable(k):
        return sum(r[k] for r in report) >= 30 and len({r["cell"] for r in report if r[k]}) == 16

    return dict(
        review_eligible=acceptable("gate") and acceptable("retained"),
        jobs=report,
        trajectories=trajectory(folder, rows),
    )


def control_table(folder):
    table = {}
    for p in sorted(folder.glob("runs/*/done.json")):
        result = read(p)["stats"]
        cap = result["joint_steps"]
        if cap:
            table[result["job"]] = read(p.parent / "frames" / f"{cap:06d}.json")["controls"]
    path = folder / "controls.json"
    write(path, table)
    return path


def warm_table(folder):
    from io import StringIO
    import csv
    from .storage import atomic

    buffer = StringIO()
    cols = ["gate_status", "gate_step", "gate_min", "joint_steps", "wall_seconds"]
    writer = csv.writer(buffer)
    writer.writerow(["id", "wd", "format", "gate_bind", *cols])
    for p in sorted(folder.glob("runs/*/done.json")):
        result = read(p)["stats"]
        job = read(p.parent / "job.json")
        for fmt, rate in result["gate_rates"].items():
            writer.writerow([job["id"], job["wd"], fmt, rate, *[result[c] for c in cols]])
    name = folder / "warm.csv"
    atomic(name, buffer.getvalue())
    return name


class WarmupFailed(RuntimeError):
    """Neither W candidate meets the prespecified binding criteria."""


def _development(folder, a, gpus, phase):
    phase("banks")
    bankdir = folder / "banks"
    prepare(bankdir, "development", study()["seeds"]["data_seed"])
    phase("W")
    rows = _run_phase(folder, bankdir, a, gpus, "W")
    candidates = {0.1: {}, 0.3: {}}
    for j, r in rows:
        candidates[j["wd"]][(j["depth"], j["pe"], j["fmt"]), j["block"]] = (
            r["gate_step"],
            r["gate_status"],
            r["gate_min"],
        )
    warm_table(folder)
    wd = choose_warm(candidates)
    write(folder / "W-selection.json", dict(selected_wd=wd))
    if wd is None:
        raise WarmupFailed("No eligible W configuration. Stop before V.")
    phase("V")
    review = _review_v(folder, _run_phase(folder, bankdir, a, gpus, "V", wd))
    write(folder / "V-review.json", review)
    complete(
        folder,
        [
            warm_table(folder),
            control_table(folder),
            folder / "W-selection.json",
            folder / "V-review.json",
            bankdir / "manifest.json",
            folder / "W-jobs.json",
            folder / "V-jobs.json",
            *sorted((folder / "runs").glob("*/done.json")),
            *sorted((folder / "runs").glob("*/gates/*.json")),
            *sorted((folder / "runs").glob("*/frames/*.json")),
        ],
        review_eligible=review["review_eligible"],
        wd=wd,
    )
    print("Development receipts ready.", flush=True)


def train(args, *, decision=None, mark=None):
    if args.stage != "development" and (
        not decision or decision.get("approved") is not True or mark is None
    ):
        raise PermissionError("Use ./lab rq2 for the frozen gate and confirmation sequence")
    a, folder = start(args, args.stage)
    with exclusive(folder / ".controller"):
        if args.stage == "development":
            from .round1 import execute

            return execute(args, a, folder)
        if (folder / "complete.json").is_file():
            upstream(folder, args.stage)
            print("Phase already complete")
            return
        gpus = devices(args.gpus)
        if not args.source:
            raise ValueError("Confirmation requires --source <completed-development-directory>")
        dev = Path(args.source).resolve()
        receipt = upstream(dev, "development")
        if not receipt["review_eligible"] or a.get("upstream") != sha(dev / "complete.json"):
            raise ValueError("Development review not accepted or upstream hash mismatch")
        bankdir = dev / "banks"
        verify(bankdir, read(bankdir / "manifest.json")["files"])
        if (
            receipt["wd"] != a.get("wd")
            or a["wd"] != decision["wd"]
            or a["upstream"] != decision["development_sha256"]
            or a["ablation"] is not False
            or a["decision_sha256"] != sha(folder.parent / "decision.json")
            or decision != read(folder.parent / "decision.json")
        ):
            raise ValueError("Confirmation does not match the frozen W/V decision")
        stages = ["A", "B"]
        files = []
        for phase in stages:
            mark(phase)
            records = _run_phase(folder, bankdir, a, gpus, phase, receipt["wd"])
            files += [folder / (phase + "-jobs.json")]
            files += [folder / "runs" / j["id"] / "done.json" for j, _ in records]
        write(folder / "shapes.json", read(bankdir / "shapes.json"))
        complete(
            folder,
            files + [warm_table(folder), control_table(folder), folder / "shapes.json"],
            stages=stages,
            wd=a["wd"],
            parent=fingerprint(receipt),
            decision_sha256=a["decision_sha256"],
        )
        print("Training complete. No held-out scores have been computed.")
        print("Receipt", sha(folder / "complete.json"), flush=True)
