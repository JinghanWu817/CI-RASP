"""Single-host GPU dispatch. Workers only touch their own job directories."""

from __future__ import annotations
from pathlib import Path
import time
from .policy import study, require_approval, ROOT
from .matrix import jobs
from .rq2.panels import split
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


def _run(queue, device, folder, bankdir, warm_only=False):
    import torch
    from .rq2.worker import run_job

    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    data = None
    for j in queue:
        out = folder / "runs" / j["id"]
        with exclusive(out / ".lock"):
            identity(out / "job.json", j)
            done_path = out / ("warm-done.json" if warm_only else "done.json")
            if j["phase"] == "V" and not warm_only:
                prior = read(out / "warm-done.json")
                if prior["signature"] != j["signature"]:
                    raise ValueError("V warm-up signature mismatch")
                verify(out, prior["snapshots"])
            if done_path.exists():
                result = read(done_path)
                if result["signature"] != j["signature"]:
                    raise ValueError("Mismatched completion")
                verify(out, result["snapshots"])
            else:
                if data is None:
                    data = load_banks(bankdir)
                    panels, manifest = split(data)
                    if manifest != read(bankdir.parent / "panels.json"):
                        raise ValueError("Binding panels differ from the development assignment")
                    data.update(panels)
                print(f"{device} starting {j['id']}", flush=True)
                write(out / "started.json", {"unix": time.time(), "device": device})
                stats = run_job(j, data, out, device, study()["training"], warm_only=warm_only)
                paths = sorted((out / "snapshots").glob("*.pt")) + [out / "stage1.pt"]
                paths += [p.with_suffix(".sha256.json") for p in paths]
                if j["phase"] in ("W", "V", "VP"):
                    paths += sorted((out / "gates").glob("*.json"))
                    paths += sorted((out / "frames").glob("*.json"))
                if (
                    j["joint_steps"]
                    and not warm_only
                    and not (out / "snapshots" / f"{j['joint_steps']:06d}.pt").is_file()
                ):
                    raise RuntimeError("Missing final decoder")
                result = dict(
                    signature=j["signature"],
                    stats=stats,
                    snapshots={str(p.relative_to(out)): sha(p) for p in paths},
                )
                write(done_path, result)
                print(f"{device} finished {j['id']}", flush=True)


def _run_phase(folder, bankdir, a, gpus, phase, wd=None, tau=None, *, warm_only=False):
    tasks = list(jobs(phase, wd, tau))
    if phase == "C":
        parents = {p["block"]: p for p in jobs("P", wd, tau)}
        for j in tasks:
            parent = parents[j["block"]]
            root = folder / "runs" / parent["id"]
            done = read(root / "done.json")
            digest = sha(root / "stage1.pt")
            if (
                digest != done["snapshots"]["stage1.pt"]
                or digest != done["stats"]["stage1_sha256"]
                or parent["seed"] != j["seed"]
                or done["stats"]["gate_step"] != tau
            ):
                raise ValueError("Wrong mixed warm-up for C")
            j.update(parent_id=parent["id"], parent_sha256=digest)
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
    dispatch(_run, tasks, gpus, folder, bankdir, warm_only)
    done = "warm-done.json" if warm_only else "done.json"
    return [(j, read(folder / "runs" / j["id"] / done)["stats"]) for j in tasks]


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
    for root in sorted(folder.glob("runs/*")):
        p = root / "done.json"
        if not p.exists():
            p = root / "warm-done.json"
        if not p.is_file():
            continue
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
    from . import gates
    from .rq2.review import trajectory

    gates.validate_policy(study())
    phase("banks")
    bankdir = folder / "banks"
    data = prepare(bankdir, "development", study()["seeds"]["data_seed"])
    identity(folder / "panels.json", split(data)[1])
    phase("W")
    _run_phase(folder, bankdir, a, gpus, "W")
    warm_table(folder)
    selection = gates.w_selection(folder, a["release"])
    identity(folder / "W-selection.json", selection)
    wd, tau = selection["wd"], selection["tau"]
    if wd is None:
        raise WarmupFailed("No common W window. Stop before V.")
    phase("V")
    _run_phase(folder, bankdir, a, gpus, "V", wd, tau, warm_only=True)
    _run_phase(folder, bankdir, a, gpus, "VP", wd, tau)
    warm = gates.v_warm(folder, a["release"], wd, tau)
    identity(folder / "V-warm.json", warm)
    report = dict(review_eligible=False, jobs=[], trajectories={}, tau=tau)
    if warm["approved"]:
        rows = _run_phase(folder, bankdir, a, gpus, "V", wd, tau)
        measures = gates.v_joint(folder, a["release"], warm)
        checks, _ = gates._checks(measures)
        report.update(
            review_eligible=all(checks.values()),
            jobs=measures,
            trajectories=trajectory(folder, rows),
        )
    write(folder / "V-review.json", report)
    complete(
        folder,
        [
            warm_table(folder),
            control_table(folder),
            bankdir / "manifest.json",
            *(
                folder / name
                for name in (
                    "panels.json",
                    "W-selection.json",
                    "V-warm.json",
                    "V-review.json",
                    "W-jobs.json",
                    "V-jobs.json",
                    "VP-jobs.json",
                )
            ),
            *(
                p
                for pattern in ("*/*done.json", "*/gates/*.json", "*/frames/*.json")
                for p in sorted((folder / "runs").glob(pattern))
            ),
        ],
        review_eligible=report["review_eligible"],
        wd=wd,
        tau=tau,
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
        choice = folder.parent / "c-choice.json"
        selection = read(choice)
        tau = receipt["tau"]
        if (
            set(selection) != {"decision_sha256", "include_c"}
            or type(selection["include_c"]) != bool
            or selection["decision_sha256"] != a["decision_sha256"]
            or a["choice_sha256"] != sha(choice)
            or tau != decision["tau"]
            or a["tau"] != tau
        ):
            raise ValueError("Missing or inconsistent C review")
        stages = ["A", "B"] + (["P", "C"] if selection["include_c"] else [])
        files = []
        for phase in stages:
            mark(phase)
            records = _run_phase(folder, bankdir, a, gpus, phase, receipt["wd"], tau)
            files += [folder / (phase + "-jobs.json")]
            files += [folder / "runs" / j["id"] / "done.json" for j, _ in records]
        write(folder / "shapes.json", read(bankdir / "shapes.json"))
        complete(
            folder,
            files + [warm_table(folder), control_table(folder), folder / "shapes.json"],
            stages=stages,
            tau=tau,
            choice_sha256=a["choice_sha256"],
            wd=a["wd"],
            parent=fingerprint(receipt),
            decision_sha256=a["decision_sha256"],
        )
        print("Training complete. No held-out scores have been computed.")
        print("Receipt", sha(folder / "complete.json"), flush=True)
