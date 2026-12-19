"""Single-host GPU dispatch. Workers only touch their own job directories."""

from __future__ import annotations
from pathlib import Path
import time
from .policy import study, require_approval, ROOT
from .matrix import STAGES, assigned, parent_key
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


def priority(j):
    """Approximate per-update cost. Only scheduling depends on this value."""
    if not j["joint_steps"]:
        return j["warm_steps"]
    weight = {"mix": 2.0, "JI": 1.9, "JF": 1.45, "MD": 0.65}.get(j["fmt"], 1.0)
    return weight * (j["depth"] - 1) * j["joint_steps"]


def _claim(work, counter):
    while True:
        with counter.get_lock():
            if counter.value >= len(work):
                return
            i = counter.value
            counter.value += 1
        yield work[i]


def _worker(rank, fn, work, counter, devices, extra):
    fn(_claim(work, counter), devices[rank], *extra)


def dispatch(fn, work, devices, *extra):
    """Four long-lived workers pull long jobs first. Failure stops sibling ranks."""
    from torch.multiprocessing import spawn, get_context

    work = sorted(work, key=priority, reverse=True)
    if not work:
        return
    index = get_context("spawn").Value("i", 0)
    spawn(_worker, args=(fn, work, index, devices, extra), nprocs=len(devices), join=True)


def _run(queue, device, folder, bankdir):
    import torch
    from .rq2.worker import run_job
    from .seal import artifacts, _check_job

    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    data = None
    for j in queue:
        out = folder / "runs" / j["id"]
        with exclusive(out / ".lock"):
            identity(out / "job.json", j)
            done_path = out / "done.json"
            if done_path.exists():
                _check_job(out, j)
                continue
            if data is None:
                data = load_banks(bankdir)
                panels, manifest = split(data)
                if manifest != read(folder / "panels.json"):
                    raise ValueError("Binding panels differ from the original assignment")
                data.update(panels)
            print(f"{device} starting {j['id']}", flush=True)
            write(out / "started.json", {"unix": time.time(), "device": device})
            stats = run_job(j, data, out, device, study()["training"])
            records = {name: sha(out / name) for name in artifacts(j)}
            write(done_path, dict(signature=j["signature"], stats=stats, snapshots=records))
            print(f"{device} finished {j['id']}", flush=True)


def parents_for(folder, tasks):
    """Map all three identity axes. A seed alone cannot identify the decoder."""
    table = {}
    for j in tasks:
        path = folder / "runs" / j["id"]
        done = read(path / "done.json")
        stats = done["stats"]
        digest = sha(path / "stage1.pt")
        key = parent_key(j)
        if (
            key in table
            or done["signature"] != j["signature"]
            or read(path / "job.json") != j
            or stats["job"] != j["id"]
            or stats["joint_steps"] != 0
            or digest != done["snapshots"]["stage1.pt"]
            or digest != stats["stage1_sha256"]
            or stats["gate_step"] != j["tau"]
        ):
            raise ValueError("Mixed parent identity, checksum or budget mismatch")
        table[key] = j, digest
    return table


def train(args, gpus, mark):
    from .rq2.diagnostics import summarize_training

    approval, folder = start(args, "confirmation")
    with exclusive(folder / ".controller"):
        if (folder / "complete.json").is_file():
            upstream(folder, "confirmation")
            return
        mark("banks")
        bank = folder / "banks"
        data = prepare(bank, "development", study()["seeds"]["data_seed"])
        identity(folder / "panels.json", split(data)[1])
        del data
        files = [bank / "manifest.json", folder / "panels.json", folder / "shapes.json"]
        identity(folder / "shapes.json", read(bank / "shapes.json"))
        bank_hash = sha(files[0])
        release = approval["release"]

        def roster(stage, parents=None):
            tasks = assigned(stage, bank_hash, release, parents)
            name = folder / f"{stage}-jobs.json"
            identity(name, tasks)
            files.append(name)
            files.extend(folder / "runs" / j["id"] / "done.json" for j in tasks)
            return tasks

        mark("P")
        pre = roster("P")
        dispatch(_run, pre, gpus, folder, bank)
        parents = parents_for(folder, pre)
        mark("A+B")
        joint = roster("A", parents) + roster("B", parents)
        dispatch(_run, joint, gpus, folder, bank)
        mark("diagnostics")
        files.extend(summarize_training(folder, pre + joint))
        complete(folder, files, stages=list(STAGES), tau=approval["tau"], wd=approval["wd"])
