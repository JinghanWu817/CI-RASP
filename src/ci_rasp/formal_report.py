"""One local RQ2 return archive. Export only named aggregates and scalar diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .matrix import specs
from .policy import release_id
from .round_report import (
    _aggregates,
    _archive,
    _csv,
    _diagnostics,
    _numbers,
    _optional,
    _partial,
    _public,
    _windows,
)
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
    result = {}
    for name in _aggregates(receipt) if stage == "development" else names:
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["files"].get(name):
            raise ValueError(f"Missing or changed {stage} aggregate")
        result[name] = data
    return receipt, result


def _progress(main, stages):
    """Return durable cursors only for the assigned matrix."""
    if (main / "runs").is_symlink():
        raise ValueError("Redirected training records")
    rows = [["id", "done", "resume_stage", "resume_step", "gate_step", "gate_min", "wall_seconds"]]
    counts = dict.fromkeys(stages, 0)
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


def _choice(path, decision_digest):
    data = path.read_bytes()
    choice = json.loads(data)
    if (
        not isinstance(choice, dict)
        or set(choice) != {"decision_sha256", "include_c"}
        or type(choice["include_c"]) is not bool
        or choice["decision_sha256"] != decision_digest
    ):
        raise ValueError("Invalid C choice or stale decision")
    return choice["include_c"], data


def package_formal(root: Path, *, status: str, phase: str, reason: str | None = None) -> Path:
    """The controller supplies sanitized metadata, gate decision and failure reason."""
    if status not in ("COMPLETE", "REVIEW", "STOPPED"):
        raise ValueError("Unknown RQ2 return status")
    root = Path(root)
    dev, main, score = (root / name for name in ("rq2-dev", "rq2-main", "rq2-score"))
    choice_path = root / "c-choice.json"
    if not root.is_absolute() or any(
        d.is_symlink() for d in (root, dev, main, score, choice_path, root / "decision.json")
    ):
        raise ValueError("Redirected RQ2 directory")
    release = release_id()
    decision = _optional(root / "decision.json")
    pending = status == "REVIEW" and phase == "C-review"
    if status == "REVIEW" and (main.exists() or score.exists() or choice_path.exists()):
        raise ValueError("A review must precede confirmation")
    if status != "STOPPED" and (
        decision.get("release") != release
        or decision.get("approved") is not (status == "COMPLETE" or pending)
        or (pending and type(decision.get("tau")) is not int)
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
    stages = ["A", "B"]
    windows = []
    include_c = None
    choice_digest = None
    try:
        if choice_path.exists():
            if decision.get("approved") is not True or type(decision.get("tau")) is not int:
                raise ValueError("C choice without an approved W/V decision")
            include_c, raw = _choice(choice_path, decision_digest)
            files["c-choice.json"] = raw
            choice_digest = hashlib.sha256(raw).hexdigest()
            if include_c:
                stages += ["P", "C"]
        counts, diagnostics = _diagnostics(dev)
        files.update({"dev/" + name: data for name, data in diagnostics.items()})
        if main.is_dir() and status != "REVIEW":
            jobs, files["main/jobs.csv"] = _progress(main, stages)
            counts.update(jobs)
    except (OSError, ValueError, TypeError, AttributeError):
        if status != "STOPPED":
            raise
        incomplete.append("partial worker diagnostics")

    if not (dev / "complete.json").is_file():
        # W may legitimately stop before a development receipt exists.
        if (
            pending
            or status == "COMPLETE"
            or (status == "REVIEW" and decision.get("development_sha256"))
        ):
            raise ValueError("Development receipt missing")
        data = _partial(dev)
        windows = _windows(data)
        files.update({"dev/" + k: v for k, v in data.items()})
    else:
        try:
            development, data = _checked(dev, "development", (), release)
            digest = sha(dev / "complete.json")
            if decision.get("development_sha256") != digest:
                raise ValueError("Decision does not match the development receipt")
            if "tau" in decision or "tau" in development:
                w = json.loads(data["W-selection.json"])
                v = json.loads(data["V-warm.json"])
                parent = decision.get("c_parent", {})
                if (
                    type(decision.get("tau")) is not int
                    or any(
                        (r.get("tau"), r.get("wd")) != (decision["tau"], decision["wd"])
                        for r in (development, w, v)
                    )
                    or decision["approved"] is not development["review_eligible"]
                    or parent.get("W") != w["c_parent"]
                    or parent.get("V") != v["c_parent"]
                ):
                    raise ValueError("Inconsistent W/V selection")
            windows = _windows(data)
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
                if training["stages"] != stages or (
                    "tau" in decision
                    and (
                        include_c is None
                        or training.get("choice_sha256") != choice_digest
                        or decision["tau"] != training.get("tau")
                        or decision["wd"] != training.get("wd")
                    )
                ):
                    raise ValueError("Training roster does not match the C choice")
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
            choice_sha256=choice_digest,
            include_c=include_c,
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
    if pending:
        action = (
            "W and V passed. Review the parent minima and explicitly include or omit C "
            "before starting formal training or independent scoring."
        )
    lines = ["# CI-RASP · RQ2", "", f"**{status}** · {phase}", "", action]
    if reason:
        lines.extend(["", reason])
    lines += windows
    if include_c is not None:
        lines.extend(
            [
                "",
                (
                    "C was included (6 parents, 48 branches)."
                    if include_c
                    else "C was omitted by choice."
                ),
            ]
        )
    if counts:
        lines.extend(["", "| Stage | Completed jobs |", "|---|---:|"])
        lines.extend(f"| {key} | {n} |" for key, n in counts.items())
    if decision.get("counts"):
        measures = _public(decision["counts"])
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
