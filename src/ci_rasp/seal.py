"""Check the complete A/B training record before creating the independent panel."""

from pathlib import Path

from .matrix import jobs
from .policy import release_id
from .scoring import frames
from .storage import fingerprint, read, sha, verify
from .study import upstream

JOBS_PER_STAGE = 160


def _check_job(root, job):
    done = read(root / "done.json")
    stats = done["stats"]
    cap = job["joint_steps"]
    if (
        read(root / "job.json") != job
        or done["signature"] != job["signature"]
        or stats["job"] != job["id"]
        or stats["joint_steps"] != cap
    ):
        raise ValueError(f"Training identity mismatch for {job['id']}")

    grid = frames(cap) if job["phase"] == "B" else range(0, cap + 1, 16000)
    weights = [Path("stage1.pt"), *(Path(f"snapshots/{t:06d}.pt") for t in grid)]
    pairs = {str(p): str(p.with_suffix(".sha256.json")) for p in weights}
    manifest = done["snapshots"]
    if set(manifest) != set(pairs) | set(pairs.values()):
        raise ValueError(f"Incomplete snapshot schedule for {job['id']}")
    if stats["stage1_sha256"] != manifest["stage1.pt"]:
        raise ValueError(f"Warm-up checksum mismatch for {job['id']}")
    # Stream each file exactly once. The sidecars must also agree with done.json.
    verify(root, manifest)
    for name, sidecar in pairs.items():
        if read(root / sidecar)["sha256"] != manifest[name]:
            raise ValueError(f"Snapshot sidecar mismatch for {job['id']} at {name}")


def verify_training(dev: Path, main: Path, decision: dict) -> None:
    """Require a single release, the selected W setting and every assigned checkpoint."""
    release = release_id()
    for folder, run_id in ((dev, "rq2-dev"), (main, "rq2-main")):
        meta = read(folder / "identity.json")
        if meta["release"] != release or meta["run_id"] != run_id:
            raise ValueError(f"Wrong release or run for {run_id}")
    prior = upstream(dev, "development")
    receipt = upstream(main, "confirmation")
    selected = main.parent / "decision.json"
    if (
        receipt["parent"] != fingerprint(prior)
        or receipt["stages"] != ["A", "B"]
        or receipt["wd"] != prior["wd"]
        or receipt["wd"] != decision["wd"]
        or receipt["decision_sha256"] != sha(selected)
        or read(selected) != decision
    ):
        raise ValueError("Training receipt differs from the development decision")

    bank = dev / "banks"
    banksum = prior["files"]["banks/manifest.json"]
    files = read(bank / "manifest.json")["files"]
    verify(bank, files)
    if files["shapes.json"] != receipt["files"]["shapes.json"]:
        raise ValueError("Training exclusions differ from verified development shapes")

    # Rebuild ordered assignments before reading any large checkpoint files.
    assignments = []
    for stage in receipt["stages"]:
        name = f"{stage}-jobs.json"
        expected = list(jobs(stage, decision["wd"]))
        for job in expected:
            job["signature"] = fingerprint([job, banksum, release])
        if (
            len(expected) != JOBS_PER_STAGE
            or name not in receipt["files"]
            or read(main / name) != expected
        ):
            raise ValueError(f"Wrong seed, configuration or job signature in {name}")
        assignments.extend(expected)
    required = {f"runs/{job['id']}/done.json" for job in assignments}
    recorded = {p for p in receipt["files"] if p.endswith("/done.json")}
    if len(required) != 2 * JOBS_PER_STAGE or recorded != required:
        raise ValueError("Training receipt does not cover the complete A/B matrix")
    for job in assignments:
        _check_job(main / "runs" / job["id"], job)
