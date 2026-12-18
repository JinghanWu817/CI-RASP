"""Small, local-only review archives for the first development round."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from .formats import FORMATS
from .matrix import specs
from .storage import atomic, read, sha
from .study import upstream

AGGREGATES = ("warm.csv", "W-selection.json", "V-review.json", "controls.json")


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


def _events(path, job_id, rows):
    """Read scalar telemetry only. Keep the last interval when a restart replays a step."""
    stats = {}
    peak = seconds = None
    starts = 0
    if not path.is_file() or path.is_symlink():
        return peak, seconds, starts
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            mem, elapsed = _numbers(entry, ("peak_mib", "seconds"))
            if mem is not None:
                peak = max(peak or 0, mem)
            if elapsed is not None:
                seconds = max(seconds or 0, elapsed)
            starts += entry.get("event") == "start"
            if entry.get("event") == "train":
                row = list(_numbers(entry, rows[0][1:]))
                if row[0] in (1, 2) and type(row[1]) is int:
                    stats[row[0], row[1]] = [job_id, *row]
    rows.extend(stats[k] for k in sorted(stats))
    return peak, seconds, max(0, starts - 1)


def _series(root, job_id, gates, curves):
    for p in sorted((root / "gates").glob("*.json")):
        row = _optional(p)
        for fmt, rates in row.get("formats", {}).items():
            if fmt in FORMATS:
                gates.append(
                    [job_id, fmt, *_numbers(row, gates[0][2:6]), *_numbers(rates, gates[0][6:])]
                )
    for p in sorted((root / "frames").glob("*.json")):
        row = _optional(p)
        for panel in ("matched", "dev4", "fresh"):
            for fmt, rates in row.get(panel, {}).items():
                if fmt in FORMATS:
                    curves.append(
                        [
                            job_id,
                            fmt,
                            panel,
                            *_numbers(row, curves[0][3:5]),
                            *_numbers(rates, curves[0][5:]),
                        ]
                    )


def _diagnostics(folder):
    jobs = [["id", "done", "resume_stage", "resume_step", "peak_mib", "seconds", "restarts"]]
    gates = [
        ["id", "format", "step", "minimum", "streak", "passed", "views", "src", "dst", "bind"]
    ]
    curves = [
        [
            "id",
            "format",
            "panel",
            "step",
            "matched_full",
            "views",
            "src",
            "dst",
            "bind",
            "J",
            "acc",
            "final_rms",
            "common_rms",
        ]
    ]
    train = [
        [
            "id",
            "stage",
            "step",
            "n",
            "lr",
            "binding",
            "ci",
            "order",
            "acc",
            "bind",
            "src",
            "dst",
            "grad_norm",
            "stage_examples",
            "stage_tokens",
            "stage_padding",
            "seconds",
            "peak_mib",
        ]
    ]
    for phase in ("W", "V"):
        for job in specs(phase):
            name = job["id"]
            root = folder / "runs" / name
            if not root.is_dir() or root.is_symlink():
                continue
            resume = _optional(root / "resume.json")
            done = _optional(root / "done.json")
            peak, seconds, restarts = _events(root / "train.jsonl", name, train)
            jobs.append(
                [name, bool(done), *_numbers(resume, ("stage", "step")), peak, seconds, restarts]
            )
            _series(root, name, gates, curves)
    counts = {
        phase: sum(r[0].startswith(phase) and r[1] for r in jobs[1:]) for phase in ("W", "V")
    }
    return counts, {
        k: _csv(v)
        for k, v in (
            ("jobs.csv", jobs),
            ("gates.csv", gates),
            ("curves.csv", curves),
            ("train.csv", train),
        )
    }


def _summary(status, phase, reason, counts, selection, review, preflight):
    lines = ["# CI-RASP development review", "", f"**{status}** · {phase}", ""]
    if reason:
        lines.extend([reason, ""])
    if isinstance(preflight.get("wall_seconds"), (int, float)):
        lines.append(f"Elapsed wall time was {preflight['wall_seconds']/3600:.2f} hours.")
    if counts:
        lines.append(f"Completed jobs include {counts['W']} in W and {counts['V']} in V.")
    if "selected_wd" in selection:
        wd = selection["selected_wd"]
        lines.append(
            f"W selected weight decay {wd}." if wd is not None else "Neither W setting qualified."
        )
    if review.get("jobs"):
        runs = review["jobs"]
        lines += [
            "",
            "## V checks",
            "",
            "| Measure | Jobs |",
            "|---|---:|",
            f"| Warm-up passed | {sum(r['gate'] for r in runs)}/{len(runs)} |",
            f"| Binding retained | {sum(r['retained'] for r in runs)}/{len(runs)} |",
            f"| Final window drift within 2 pp | {sum(r['within_two_pp'] for r in runs)}/{len(runs)} |",
            "",
            "Eligibility requires 30 of 32 jobs and all 16 cells for each of the first two checks.",
            "Check the applicable stability rule alongside curves.csv and the controls in controls.json.",
        ]
    lines += [
        "",
        "This development archive covers W and V only. See the controller log for subsequent stages.",
        "Check jobs.csv for worker times and peak allocated memory. Partial runs may have missing values.",
    ]
    return ("\n".join(lines) + "\n").encode()


def _archive(folder, status, files, *, prefix="round1"):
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
                raise OSError("Invalid round-one archive")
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


def package(folder: Path, *, status: str, phase: str, reason: str | None = None) -> Path:
    """The controller supplies sanitized preflight metadata and a public reason code."""
    if status not in ("STOPPED", "REVIEW", "REVIEW_INELIGIBLE"):
        raise ValueError("Unknown round-one status")
    folder = Path(folder)
    preflight = _optional(folder / "preflight.json")
    files = {}
    selection, review = {}, {}
    if status != "STOPPED":
        receipt = upstream(folder, "development")
        for name in AGGREGATES:
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != receipt["files"].get(name):
                raise ValueError("Review aggregate missing from development receipt")
            files[name] = data
        selection = json.loads(files["W-selection.json"])
        review = json.loads(files["V-review.json"])
        if not (review["review_eligible"] is receipt["review_eligible"] is (status == "REVIEW")):
            raise ValueError("Inconsistent V review status")
        files["receipt.txt"] = (sha(folder / "complete.json") + "\n").encode()
    else:
        # A failed W gate leaves these two domain reports, but no completion receipt.
        if _optional(folder / "identity.json").get("stage") == "development":
            w = _optional(folder / "W-selection.json")
            if "selected_wd" in w and w["selected_wd"] in (None, 0.1, 0.3):
                selection = {"selected_wd": w["selected_wd"]}
                files["W-selection.json"] = json.dumps(selection).encode()
                warm = folder / "warm.csv"
                if warm.is_file() and not warm.is_symlink():
                    files["warm.csv"] = warm.read_bytes()
    try:
        counts, diagnostics = _diagnostics(folder)
        files.update(diagnostics)
    except (OSError, ValueError, TypeError, AttributeError):
        if status != "STOPPED":
            raise
        counts = None
    files["preflight.json"] = json.dumps(preflight, indent=2).encode()
    files["status.json"] = json.dumps(
        dict(status=status, phase=phase, reason=reason, completed=counts), indent=2
    ).encode()
    files["summary.md"] = _summary(status, phase, reason, counts, selection, review, preflight)
    return _archive(folder, status, files)
