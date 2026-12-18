"""One local RQ2 return archive. Export only named aggregates and scalar diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .matrix import specs
from .policy import release_id
from .round_report import AGGREGATES, _archive, _csv, _diagnostics, _numbers, _optional
from .storage import fingerprint, read, sha
from .study import upstream


SCORES = (
    "summary/README.md",
    "summary/curves.csv",
    "summary/primary.json",
    "summary/secondary.json",
)


def _checked(folder, stage, names, release, parent=None):
    """Verify each receipt and its upstream link before exporting any files."""
    meta = read(folder / "identity.json")
    if meta["release"] != release or meta["run_id"] != folder.name:
        raise ValueError("Wrong RQ2 release or run")
    receipt = upstream(folder, stage)
    if parent is not None and receipt.get("parent") != fingerprint(parent):
        raise ValueError(f"Wrong parent receipt for {stage}")
    if stage == "confirmation" and receipt["stages"] != ["A", "B"]:
        raise ValueError("Expected A and B confirmation")
    result = {}
    for name in names:
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["files"].get(name):
            raise ValueError(f"Missing or changed {stage} aggregate")
        result[name] = data
    return receipt, result


def _progress(main):
    """Return durable A/B cursors for interrupted and completed jobs."""
    rows = [["id", "done", "resume_stage", "resume_step", "gate_step", "gate_min", "wall_seconds"]]
    counts = {"A": 0, "B": 0}
    for phase in counts:
        for job in specs(phase):
            root = main / "runs" / job["id"]
            if not root.is_dir() or root.is_symlink():
                continue
            cursor = _optional(root / "resume.json")
            done = _optional(root / "done.json")
            counts[phase] += bool(done)
            stats = done.get("stats", {})
            rows.append(
                [
                    job["id"],
                    bool(done),
                    *_numbers(cursor, ("stage", "step")),
                    *_numbers(stats, rows[0][4:]),
                ]
            )
    return counts, _csv(rows)


def _json(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


# The controller records only aggregates. Keep this independent allowlist so a
# future addition to local telemetry cannot export host paths or identifiers.
_PUBLIC = set(
    """
    release phase attempt wall_seconds offline passed tests skipped python numpy
    torch free_gib gpu cuda tf32 devices device name total_mib free_mib peak_mib
    seconds profiles depth pe fmt warm joint binding src dst bind grad_norm tokens
    ci order acc checkpoint_verified max_logit_error ji_slots approved wd
    development_sha256 checks counts reasons gate gate_cells retained retained_cells
    stable w_pass
""".split()
)


def _public(value):
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k in _PUBLIC}
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def package_formal(root: Path, *, status: str, phase: str, reason: str | None = None) -> Path:
    """The controller supplies sanitized metadata, gate decision and failure reason."""
    if status not in ("COMPLETE", "REVIEW", "STOPPED"):
        raise ValueError("Unknown RQ2 return status")
    root = Path(root)
    dev, main, score = (root / name for name in ("rq2-dev", "rq2-main", "rq2-score"))
    if any(d.is_symlink() for d in (dev, main, score)):
        raise ValueError("Redirected RQ2 directory")
    release = release_id()
    decision = _optional(root / "decision.json")
    if status != "STOPPED" and (
        decision.get("release") != release
        or decision.get("approved") is not (status == "COMPLETE")
    ):
        raise ValueError("Missing or incompatible gate decision")
    files = {"dev/preflight.json": _json(_public(_optional(dev / "preflight.json")))}
    decision_digest = None
    if decision:
        raw = (root / "decision.json").read_bytes()
        if json.loads(raw) != decision:
            raise ValueError("Development decision changed during packaging")
        decision_digest = hashlib.sha256(raw).hexdigest()
        public = _public(decision)
        files["decision.json"] = raw if public == decision else _json(public)
    receipts = {}
    counts = {}
    incomplete = []
    try:
        counts, diagnostics = _diagnostics(dev)
        files.update({"dev/" + name: data for name, data in diagnostics.items()})
        if main.is_dir() and status != "REVIEW":
            jobs, files["main/jobs.csv"] = _progress(main)
            counts.update(jobs)
    except (OSError, ValueError, TypeError, AttributeError):
        if status != "STOPPED":
            raise
        incomplete.append("partial worker diagnostics")

    if not (dev / "complete.json").is_file():
        # W may legitimately stop before a development receipt exists.
        if status == "COMPLETE" or (status == "REVIEW" and decision.get("development_sha256")):
            raise ValueError("Development receipt missing")
        selection = _optional(dev / "W-selection.json")
        if "selected_wd" in selection and selection["selected_wd"] in (None, 0.1, 0.3):
            files["dev/W-selection.json"] = _json({"selected_wd": selection["selected_wd"]})
            warm = dev / "warm.csv"
            if warm.is_file() and not warm.is_symlink():
                files["dev/warm.csv"] = warm.read_bytes()
    else:
        try:
            development, data = _checked(dev, "development", AGGREGATES, release)
            digest = sha(dev / "complete.json")
            if decision.get("development_sha256") != digest:
                raise ValueError("Decision does not match the development receipt")
            receipts["development"] = digest
            files.update({"dev/" + k: v for k, v in data.items()})
            if status == "COMPLETE" or (
                status == "STOPPED" and (main / "complete.json").is_file()
            ):
                if (
                    decision.get("approved") is not True
                    or development["review_eligible"] is not True
                ):
                    raise ValueError("Development gate did not pass")
                training, data = _checked(
                    main, "confirmation", ("warm.csv", "controls.json"), release, development
                )
                if training.get("decision_sha256") != decision_digest:
                    raise ValueError("Training receipt does not match the development decision")
                receipts["confirmation"] = sha(main / "complete.json")
                files.update({"main/" + k: v for k, v in data.items()})
                if status == "COMPLETE":
                    _, data = _checked(score, "score", SCORES, release, training)
                    receipts["score"] = sha(score / "complete.json")
                    files.update(data)
        except (OSError, ValueError, TypeError, KeyError):
            if status != "STOPPED":
                raise
            incomplete.append("unverified phase aggregates")

    files["status.json"] = _json(
        dict(
            status=status,
            phase=phase,
            reason=reason,
            release=release,
            decision_sha256=decision_digest,
            completed=counts,
            receipt_sha256=receipts,
            omitted=incomplete,
        )
    )
    action = {
        "COMPLETE": "Independent scoring is complete. See [the paired results](summary/README.md).",
        "REVIEW": "The development gate stopped the run. Review decision.json before proceeding.",
        "STOPPED": "The run stopped early. Check the private job log and saved progress.",
    }[status]
    lines = ["# CI-RASP · RQ2", "", f"**{status}** · {phase}", "", action]
    if reason:
        lines.extend(["", reason])
    if counts:
        lines.extend(["", "| Stage | Completed jobs |", "|---|---:|"])
        lines.extend(f"| {key} | {n} |" for key, n in counts.items())
    if decision.get("counts"):
        measures = decision["counts"]
        lines += ["", "## Development checks", ""]
        for k, label, total in (
            ("w_pass", "Selected W setting", 64),
            ("gate", "Warm-up", 32),
            ("retained", "Binding retained", 32),
            ("stable", "Stable J", 32),
        ):
            if k in measures:
                lines.append(f"- {label} passed in {measures[k]}/{total} runs.")
    if incomplete:
        lines.extend(["", "Omitted " + " and ".join(incomplete) + "."])
    files["summary.md"] = ("\n".join(lines) + "\n").encode()
    return _archive(root, status, files, prefix="rq2")
