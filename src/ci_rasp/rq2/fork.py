"""Share one verified mixed prefix across its assigned joint readers."""

import json
import re
import shutil

from ..formats import FORMATS
from ..matrix import jobs, parent_key
from .persistence import _atomic, digest, load


def validate_assignment(job):
    """Check the frozen matrix before using any job field to locate a checkpoint."""
    phase = job.get("phase")
    if phase not in ("P", "A", "B"):
        raise ValueError("Unknown training phase")
    spec = next((j for j in jobs(phase) if j["id"] == job.get("id")), None)
    if spec is None or any(
        type(job.get(k)) is not type(v) or job[k] != v for k, v in spec.items()
    ):
        raise ValueError("Job differs from the assigned shared training matrix")
    if job.get("warm_start") or job.get("warm_sha256"):
        raise ValueError("External warm starts are not supported")
    if phase == "P":
        if "parent_id" in job or "parent_sha256" in job:
            raise ValueError("A warm-up cannot inherit another parent")
        return
    expected = next(p["id"] for p in jobs("P") if parent_key(p) == parent_key(job))
    checksum = job.get("parent_sha256")
    if (
        job.get("parent_id") != expected
        or not isinstance(checksum, str)
        or not re.fullmatch(r"[0-9a-f]{64}", checksum)
    ):
        raise ValueError("Invalid shared parent ID or digest")


def _parent(job, stage1):
    validate_assignment(job)
    if job["phase"] == "P" or job["id"] != stage1.parent.name:
        raise ValueError("Invalid branch destination")
    name = job["parent_id"]
    path = stage1.parent.parent / name / "stage1.pt"
    source = load(path, job["parent_sha256"])
    expected = dict(
        kind="stage1",
        phase="P",
        job_id=name,
        formats=list(FORMATS),
        **{k: job[k] for k in ("seed", "wd", "tau", "depth", "pe")},
    )
    if any(source.get(k) != v or type(source[k]) is not type(v) for k, v in expected.items()):
        raise ValueError("Stage-1 metadata differs from assigned parent")
    marker = path.parent / "worker.json"
    if not source.get("identity") or not marker.is_file():
        raise ValueError("Missing parent identity")
    worker = json.loads(marker.read_text())
    if worker.get("id") != name or worker.get("identity") != source["identity"]:
        raise ValueError("Parent worker identity mismatch")
    gate = source["gate"]
    records = gate.get("by_format", {})
    if (
        gate.get("gate_step") != job["tau"]
        or gate.get("gate_status") != "PARENT_FIXED"
        or set(records) != set(FORMATS)
        or set(gate.get("gate_rates", {})) != set(FORMATS)
        or gate.get("gate_min") != min(gate["gate_rates"].values())
    ):
        raise ValueError("Incomplete shared parent gate record")
    for f, record in records.items():
        rates = record.get("gate_rates", {})
        if (
            record.get("gate_step") != job["tau"]
            or set(rates) != {f}
            or not 0 <= rates[f] <= 1
            or gate["gate_rates"][f] != rates[f]
            or record.get("gate_min") != rates[f]
            or record.get("gate_status")
            not in ("PASS_FIXED", "BELOW_GATE_FIXED", "UNSTABLE_FIXED")
        ):
            raise ValueError(f"Wrong warm-up record for {f}")
    return path, source, gate if job["phase"] == "A" else records[job["fmt"]]


def _totals(source, recovered, key):
    prefix = source[key]
    counts = recovered[key] if recovered is not None else prefix
    for record in (prefix, counts):
        if set(record) != {"1", "2"} or any(type(n) is not int or n < 0 for n in record.values()):
            raise ValueError(f"Invalid {key}")
    if prefix["2"] or counts["1"] != prefix["1"]:
        raise ValueError(f"Unexpected joint training or inconsistent prefix in {key}")
    return counts.copy()


def _copy_prefix(path, stage1, checksum, resuming):
    """A crash before the first joint commit may leave only the decoder copy."""
    for src, dst in (
        (path, stage1),
        (path.with_suffix(".sha256.json"), stage1.with_suffix(".sha256.json")),
    ):
        if not dst.exists() and not resuming:
            with src.open("rb") as reader, _atomic(dst) as writer:
                shutil.copyfileobj(reader, writer)
        expected = checksum if dst == stage1 else digest(src)
        if not dst.is_file() or dst.samefile(src) or digest(dst) != expected:
            raise ValueError(f"Branch copy differs from parent: {dst.name}")


def restore_parent(net, job, stage1, recovered):
    """Keep the byte-identical prefix on disk even after joint training starts."""
    path, source, gate = _parent(job, stage1)
    checksum = job["parent_sha256"]
    if recovered is not None and (
        recovered["stage"] != 2
        or recovered.get("stage1_sha256") != checksum
        or recovered["gate"] != gate
    ):
        raise ValueError("Joint resume differs from assigned parent or format")
    tokens = _totals(source, recovered, "token_totals")
    padding = _totals(source, recovered, "padding_totals")
    _copy_prefix(path, stage1, checksum, recovered is not None)
    state = recovered if recovered is not None else source
    net.base.load_state_dict(state["model"])
    return gate, tokens, padding
