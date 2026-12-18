"""Initialize eight single-format C branches from one mixed P checkpoint."""

import json
import re
import shutil

from ..formats import FORMATS
from .persistence import _atomic, digest, load
from .windows import DECAYS, WINDOWS


def _parent(job, stage1):
    """Check the assignment before constructing the sibling path."""
    name = job.get("parent_id", "")
    fmt = job["fmt"]
    if not re.fullmatch(r"P0[1-6]-L4-rope-mix", name):
        raise ValueError("Invalid shared parent ID")
    block = int(name[1:3]) - 1
    child = f"C{block+1:02d}-L4-rope-{fmt}"
    if (
        job["phase"] != "C"
        or job.get("block", block) != block
        or job.get("id", child) != child
        or fmt not in FORMATS
        or (job["depth"], job["pe"]) != (4, "rope")
        or type(job["tau"]) is not int
        or job["tau"] not in WINDOWS
        or job["wd"] not in DECAYS
        or not re.fullmatch(r"[0-9a-f]{64}", job.get("parent_sha256", ""))
    ):
        raise ValueError("Invalid C branch assignment")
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
    if not source.get("identity"):
        raise ValueError("Missing parent identity")
    if marker.exists():
        worker = json.loads(marker.read_text())
        if worker["id"] != name or worker["identity"] != source["identity"]:
            raise ValueError("Parent worker identity mismatch")
    gate = source["gate"]
    records = gate.get("by_format", {})
    if gate.get("gate_step") != job["tau"] or set(records) != set(FORMATS):
        raise ValueError("Incomplete shared parent gate record")
    for f, record in records.items():
        rates = record.get("gate_rates", {})
        if (
            record.get("gate_step") != job["tau"]
            or set(rates) != {f}
            or not 0 <= rates[f] <= 1
            or ("gate_rates" in gate and gate["gate_rates"].get(f) != rates[f])
        ):
            raise ValueError(f"Wrong warm-up record for {f}")
    return path, source, records[fmt]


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
