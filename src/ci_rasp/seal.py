"""The independent panel is created only after a full read of the signed training grid."""

from pathlib import Path
import re
from dataclasses import asdict
from .formats import FORMATS
from .matrix import STAGES, assigned, parent_key
from .policy import release_id, study
from .scoring import frames
from .storage import read, sha, verify, fingerprint
from .study import upstream, parents_for


def checkpoints(j):
    if j["phase"] == "P":
        return ()
    if j["phase"] == "A":
        return range(0, j["joint_steps"] + 1, 16000)
    return frames(j["joint_steps"])


def artifacts(j):
    """Canonical manifest includes diagnostic frames, not just the decoder files."""
    weights = ["stage1.pt", *(f"snapshots/{t:06d}.pt" for t in checkpoints(j))]
    yield from weights
    yield from (str(Path(w).with_suffix(".sha256.json")) for w in weights)
    if j["phase"] == "P":
        yield from (f"gates/{t:06d}.json" for t in range(1000, j["tau"] + 1, 1000))
    else:
        ticks = (
            frames(j["joint_steps"]) if j["phase"] == "B" else range(0, j["joint_steps"] + 1, 2000)
        )
        yield from (f"frames/{t:06d}.json" for t in ticks)


def _check_job(root, job):
    from .rq2.worker import Settings, _identity

    done = read(root / "done.json")
    cfg = Settings(**study()["training"])
    expected = dict(id=job["id"], config=asdict(cfg), identity=_identity(job, cfg))
    if read(root / "worker.json") != expected or done["stats"]["identity"] != expected["identity"]:
        raise ValueError("Worker settings or job identity changed")
    stats, manifest = done["stats"], done["snapshots"]
    if (
        read(root / "job.json") != job
        or done["signature"] != job["signature"]
        or stats["job"] != job["id"]
        or stats["joint_steps"] != job["joint_steps"]
        or stats["gate_step"] != job["tau"]
        or set(manifest) != set(artifacts(job))
    ):
        raise ValueError(f"Training identity or schedule mismatch for {job['id']}")
    if stats["stage1_sha256"] != manifest["stage1.pt"]:
        raise ValueError("Warm-up checksum mismatch")
    if job["phase"] != "P" and not (
        stats["parent_sha256"] == job["parent_sha256"] == manifest["stage1.pt"]
    ):
        raise ValueError("Shared prefix mismatch")
    verify(root, manifest)
    for name, checksum in manifest.items():
        if (
            name.endswith(".pt")
            and read((root / name).with_suffix(".sha256.json"))["sha256"] != checksum
        ):
            raise ValueError(f"Snapshot sidecar mismatch at {name}")


def _verify_start(root, job, baselines):
    if job["phase"] == "P":
        return
    panel = "fresh" if job["phase"] == "A" else "cross_fresh"
    values = read(root / "frames/000000.json")[panel]
    signatures = {f: values[f]["pred_sha256"] for f in FORMATS}
    if any(
        not isinstance(s, str) or not re.fullmatch(r"[0-9a-f]{64}", s) for s in signatures.values()
    ):
        raise ValueError("Missing step-zero predictions")
    key = parent_key(job)
    if job["phase"] == "A":
        baselines[key] = signatures
    elif signatures != baselines[key]:
        raise ValueError("Step-zero predictions differ between paired branches")


def verify_training(main):
    """Rebuild every assignment from the frozen settings and the actual parent bytes."""
    cfg, release = study(), release_id()
    meta = read(main / "identity.json")
    receipt = upstream(main, "confirmation")
    if (
        meta["release"] != release
        or meta["run_id"] != "rq2-main"
        or receipt["stages"] != list(STAGES)
        or receipt["tau"] != cfg["warm_steps"]
        or receipt["wd"] != cfg["binding_design"]["wd"]
    ):
        raise ValueError("Unexpected training receipt")
    bank = main / "banks"
    records = receipt["files"]
    info = read(bank / "manifest.json")
    expected = {name: cfg["data"][name] for name in ("train", "dev", "dev4", "fresh")}
    expected["alternate"] = expected["train"]
    if (
        info["counts"] != expected
        or set(info["files"]) != {f"{k}.jsonl" for k in expected} | {"shapes.json"}
        or info["identity"]
        != fingerprint(["development", cfg["seeds"]["data_seed"], cfg["data"], []])
        or info["files"]["shapes.json"] != records["shapes.json"]
        or "panels.json" not in records
    ):
        raise ValueError("Training banks or shape exclusions changed")
    verify(bank, info["files"])
    tasks = []
    parents = None
    for phase in STAGES:
        name = f"{phase}-jobs.json"
        roster = assigned(phase, records["banks/manifest.json"], release, parents)
        if name not in records or roster != read(main / name):
            raise ValueError(f"Unexpected {phase} roster")
        tasks.extend(roster)
        if phase == "P":
            parents = parents_for(main, roster)
    required = {f"runs/{j['id']}/done.json" for j in tasks}
    if required != {n for n in records if n.endswith("/done.json")} or required != {
        p.relative_to(main).as_posix() for p in main.glob("runs/*/done.json")
    }:
        raise ValueError("Incomplete training roster")
    baselines = {}
    for j in tasks:
        path = main / "runs" / j["id"]
        _check_job(path, j)
        _verify_start(path, j, baselines)
    return sha(main / "complete.json")
