"""Publish aggregate-only verified reports to a unique ZIP with a SHA-256 sidecar."""

import csv
import io
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from .matrix import STAGES, COUNTS, jobs
from .policy import release_id
from .storage import atomic, fingerprint, read, sha
from .study import upstream
from .rq2.diagnostics import TABLES

_PUBLIC = set(
    """
release phase attempt wall_seconds offline passed tests skipped python numpy
torch free_gib gpu cuda tf32 devices device name total_mib free_mib peak_mib
peak_reserved_mib model driver compute_capability steps seconds profiles binding_guard
fused depth pe fmt warm joint binding src dst bind grad_norm tokens ci order acc
checkpoint_verified max_logit_error ji_slots wd
""".split()
)
SCORES = (
    "summary/README.md",
    "summary/curves.csv",
    "summary/primary.json",
    "summary/secondary.json",
)


def _public(value):
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k in _PUBLIC}
    if isinstance(value, list):
        return [_public(v) for v in value]
    if isinstance(value, str) and ("/" in value or "\\" in value):
        return None
    return value


def _optional(path):
    """Diagnostics may be missing or truncated after a stopped worker."""
    try:
        if not path.is_symlink():
            obj = read(path)
            if isinstance(obj, dict):
                return obj
    except (OSError, ValueError):
        pass
    return {}


def _numbers(record, names):
    for name in names:
        value = record.get(name)
        yield value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _csv(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode()


def _archive(folder, status, files, *, prefix="rq2"):
    """Publish via a new hard link so concurrent or repeated runs cannot replace a ZIP."""
    manifest = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items()))
    with NamedTemporaryFile(dir=folder, prefix=f".{prefix}-{status}-", delete=False) as tmp:
        staging = Path(tmp.name)
    target = folder / (staging.name[1:] + ".zip")
    try:
        with ZipFile(staging, "w", ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
            z.writestr("SHA256SUMS", manifest)
        with ZipFile(staging) as z:
            if z.testzip() is not None:
                raise OSError("Invalid RQ2 archive")
        checksum = sha(staging)
        os.link(staging, target)
        try:
            atomic(target.with_suffix(".zip.sha256"), f"{checksum}  {target.name}\n")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    finally:
        staging.unlink(missing_ok=True)
    return target


def _checked(root, stage, release, names, prior=None):
    meta = read(root / "identity.json")
    if meta["release"] != release or meta["run_id"] != root.name:
        raise ValueError("Wrong return bundle identity")
    result = upstream(root, stage)
    if prior is not None and result["parent"] != fingerprint(prior):
        raise ValueError("Training receipt differs from independent scores")
    files = {}
    for name in names:
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != result["files"].get(name):
            raise ValueError("Missing or changed report")
        files[name] = data
    return result, files


def _json(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def package_formal(root, *, status, phase, reason=None):
    main, score = root / "rq2-main", root / "rq2-score"
    if (
        status not in ("COMPLETE", "STOPPED")
        or not root.is_absolute()
        or any(p.is_symlink() for p in (root, main, score, main / "runs"))
    ):
        raise ValueError("Invalid RQ2 bundle location or status")
    release = release_id()
    preflight = _public(_optional(root / "preflight.json"))
    counts = dict.fromkeys(STAGES, 0)
    progress = [["id", "done", "resume_stage", "resume_step", "seconds", "peak_mib"]]
    for stage in STAGES:
        for j in jobs(stage):
            directory = main / "runs" / j["id"]
            if not directory.exists() or directory.is_symlink():
                continue
            done = _optional(directory / "done.json")
            counts[stage] += bool(done)
            cursor = _optional(directory / "resume.json")
            progress.append(
                [
                    j["id"],
                    bool(done),
                    *_numbers(cursor, ("stage", "step")),
                    *_numbers(done.get("stats", {}), ("wall_seconds", "peak_mib")),
                ]
            )
    files = {"preflight.json": _json(preflight), "progress.csv": _csv(progress)}
    receipts = {}
    if status == "COMPLETE":
        if (
            counts != COUNTS
            or preflight.get("release") != release
            or preflight["gpu"]["passed"] is not True
        ):
            raise ValueError("Missing completed training or preflight records")
        training, entries = _checked(main, "confirmation", release, TABLES)
        if training["stages"] != list(STAGES):
            raise ValueError("Wrong phases")
        files.update({"main/" + n: v for n, v in entries.items()})
        _, reports = _checked(score, "score", release, SCORES, training)
        files.update(reports)
        receipts = {f.name: sha(f / "complete.json") for f in (main, score)}
    report = dict(
        status=status,
        phase=phase,
        release=release,
        counts=counts,
        receipts=receipts,
        reason=reason,
    )
    files["status.json"] = _json(report)
    lines = [
        f"# CI-RASP RQ2 · {status}",
        "",
        f"Phase {phase}",
        "",
        f"{counts['P']}/{COUNTS['P']} mixed prefixes, {counts['A']}/{COUNTS['A']} mixed "
        f"and {counts['B']}/{COUNTS['B']} single-format models.",
    ]
    if reason:
        lines += ["", reason]
    if status == "COMPLETE":
        lines += [
            "",
            "See summary/README.md for the paired results. The main directory contains training diagnostics.",
            "",
            f"Controller time through scoring {preflight['wall_seconds']/3600:.2f} h.",
        ]
    files["summary.md"] = ("\n".join(lines) + "\n").encode()
    return _archive(root, status, files)
