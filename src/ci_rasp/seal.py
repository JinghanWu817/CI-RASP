"""Seal A/B and any approved C parents and branches before independent scoring."""

from pathlib import Path

from .formats import FORMATS
from .matrix import jobs
from .policy import release_id
from .rq2.windows import CAP, STEP, WINDOWS
from .scoring import frames
from .storage import fingerprint, read, sha, verify
from .study import upstream

JOBS_PER_STAGE = 160
PARENTS = 6


def _check_job(root, job, tau=None):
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

    phase = job["phase"]
    if tau is not None:
        step = stats.get("gate_step")
        valid = range(2 * STEP, CAP + 1, STEP) if phase == "A" else (tau,)
        if type(step) is not int or step not in valid:
            raise ValueError(f"Unexpected binding length for {job['id']}")
    if phase == "P":
        grid = ()  # The parent has no joint stage, including no step-zero decoder.
    else:
        grid = frames(cap) if phase in ("B", "C") else range(0, cap + 1, 16000)
    weights = [Path("stage1.pt"), *(Path(f"snapshots/{t:06d}.pt") for t in grid)]
    pairs = {str(p): str(p.with_suffix(".sha256.json")) for p in weights}
    manifest = done["snapshots"]
    if set(manifest) != set(pairs) | set(pairs.values()):
        raise ValueError(f"Incomplete snapshot schedule for {job['id']}")
    if stats["stage1_sha256"] != manifest["stage1.pt"]:
        raise ValueError(f"Warm-up checksum mismatch for {job['id']}")
    if phase == "C" and (
        stats.get("parent_sha256") != job["parent_sha256"]
        or manifest["stage1.pt"] != job["parent_sha256"]
    ):
        raise ValueError(f"Shared parent checkpoint mismatch for {job['id']}")
    # Stream each file exactly once. The sidecars must also agree with done.json.
    verify(root, manifest)
    for name, sidecar in pairs.items():
        if read(root / sidecar)["sha256"] != manifest[name]:
            raise ValueError(f"Snapshot sidecar mismatch for {job['id']} at {name}")


def _stages(dev, main, prior, receipt, decision, release):
    """Bind the optional roster to the human choice and this W/V run."""
    path = main.parent / "c-choice.json"
    stages = ["A", "B"]
    if not any("tau" in r for r in (prior, receipt, decision)) and not (
        path.exists() or "choice_sha256" in receipt
    ):
        return stages  # Original two-stage receipts, without a fixed budget.
    tau = decision.get("tau")
    if (
        decision.get("approved") is not True
        or decision.get("release") != release
        or decision.get("development_sha256") != sha(dev / "complete.json")
        or prior.get("review_eligible") is not True
        or type(tau) is not int
        or tau not in WINDOWS
        or any(type(r.get("tau")) is not int or r["tau"] != tau for r in (prior, receipt))
    ):
        raise ValueError("Unapproved or inconsistent development selection")
    if path.is_symlink() or not path.is_file() or receipt.get("choice_sha256") != sha(path):
        raise ValueError("Missing or changed C choice")
    choice = read(path)
    if (
        not isinstance(choice, dict)
        or set(choice) != {"decision_sha256", "include_c"}
        or type(choice["include_c"]) is not bool
        or choice["decision_sha256"] != receipt["decision_sha256"]
    ):
        raise ValueError("C choice does not match the development decision")
    return stages + (["P", "C"] if choice["include_c"] else [])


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
        or receipt["wd"] != prior["wd"]
        or receipt["wd"] != decision["wd"]
        or receipt["decision_sha256"] != sha(selected)
        or read(selected) != decision
    ):
        raise ValueError("Training receipt differs from the development decision")
    stages = _stages(dev, main, prior, receipt, decision, release)
    rosters = {p for p in receipt["files"] if p.endswith("-jobs.json")}
    if receipt["stages"] != stages or rosters != {f"{stage}-jobs.json" for stage in stages}:
        raise ValueError("Training stages differ from the approved roster")

    bank = dev / "banks"
    banksum = prior["files"]["banks/manifest.json"]
    files = read(bank / "manifest.json")["files"]
    verify(bank, files)
    if files["shapes.json"] != receipt["files"]["shapes.json"]:
        raise ValueError("Training exclusions differ from verified development shapes")

    # Rebuild ordered assignments before reading any large checkpoint files.
    assignments = []
    tau = decision.get("tau")
    counts = {"A": JOBS_PER_STAGE, "B": JOBS_PER_STAGE, "P": PARENTS, "C": PARENTS * len(FORMATS)}
    parents = {}
    for stage in stages:
        name = f"{stage}-jobs.json"
        params = (stage, decision["wd"])
        expected = list(jobs(*params) if tau is None else jobs(*params, tau))
        for job in expected:
            if stage == "P":
                done = f"runs/{job['id']}/done.json"
                if done not in receipt["files"] or job["block"] in parents:
                    raise ValueError("Missing or duplicated shared parent")
                parents[job["block"]] = (job, read(main / done)["snapshots"]["stage1.pt"])
            elif stage == "C":
                parent, digest = parents[job["block"]]
                if job["seed"] != parent["seed"]:
                    raise ValueError("Branch seed differs from its shared parent")
                job.update(parent_id=parent["id"], parent_sha256=digest)
            job["signature"] = fingerprint([job, banksum, release])
        if (
            len(expected) != counts[stage]
            or name not in receipt["files"]
            or read(main / name) != expected
        ):
            raise ValueError(f"Wrong seed, configuration or job signature in {name}")
        assignments.extend(expected)
    required = {f"runs/{job['id']}/done.json" for job in assignments}
    recorded = {p for p in receipt["files"] if p.endswith("/done.json")}
    if len(required) != len(assignments) or recorded != required:
        raise ValueError("Training receipt does not cover the complete matrix")
    for job in assignments:
        _check_job(main / "runs" / job["id"], job, tau)
