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

# The return archive contains aggregate diagnostics, never scheduler metadata,
# input examples or file locations. W can stop before producing a receipt.
_PUBLIC = (
    set(
        """
    release phase attempt wall_seconds offline passed tests skipped python numpy
    torch free_gib gpu cuda tf32 devices device name total_mib free_mib peak_mib
    seconds profiles binding_guard fused depth pe fmt warm joint binding src dst bind grad_norm tokens
    ci order acc checkpoint_verified max_logit_error ji_slots approved wd
    development_sha256 checks counts reasons gate gate_cells retained retained_cells
    stable w_pass tau c_parent W V below_90 minimum worst_seed
    selected_wd candidates mixed seed cell first_pass eligible a_pass b_pass a_by_cell
    b_by_format details status step hits rate p peak drop tolerance high_exempt
    below_95 drop_exceeded prior_rate a_cells b_cells b_min a_count a_coverage
    b_count b_coverage b_floor schedule panels_sha256
    """.split()
    )
    | set(FORMATS)
    | {f"L{d}-{p}" for d in (2, 3, 4, 6) for p in ("rope", "nope")}
)


def _public(value):
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if k in _PUBLIC}
    if isinstance(value, list):
        return [_public(v) for v in value]
    if isinstance(value, str) and ("/" in value or "\\" in value):
        return None
    return value


def _aggregates(receipt):
    return AGGREGATES + (("V-warm.json",) if "tau" in receipt else ())


def _partial(folder):
    """Only the selected W diagnostics survive a stop before V."""
    selection = _optional(folder / "W-selection.json")
    if "selected_wd" not in selection or selection["selected_wd"] not in (None, 0.1, 0.3):
        return {}
    result = {"W-selection.json": json.dumps(_public(selection), allow_nan=False).encode()}
    warm = folder / "warm.csv"
    if warm.is_file() and not warm.is_symlink():
        rows = list(csv.reader(io.StringIO(warm.read_text(encoding="utf-8"))))
        fields = {
            "id",
            "wd",
            "format",
            "step",
            "gate_bind",
            "gate_status",
            "gate_step",
            "gate_min",
            "joint_steps",
            "wall_seconds",
        }
        if rows and rows[0][:1] == ["id"] and set(rows[0]) <= fields:
            ids = {job["id"] for job in specs("W")}
            allowed = {"PASS", "TRACE_24K", "BELOW_GATE_24K", *FORMATS}
            result["warm.csv"] = _csv(
                [rows[0]]
                + [
                    row
                    for row in rows[1:]
                    if len(row) == len(rows[0])
                    and row[0] in ids
                    and all(c in allowed or c.replace(".", "", 1).isdigit() for c in row[1:])
                ]
            )
    return result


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


def _series(root, job, gates, curves):
    job_id = job["id"]
    dw = job["phase"] == "W" or (job["phase"] == "V" and job["fmt"] == "mix")
    if (root / "gates").is_symlink() or (root / "frames").is_symlink():
        raise ValueError("Redirected development record")
    for p in sorted((root / "gates").glob("*.json")):
        row = _optional(p)
        for key, panel in (("formats", "D_W" if dw else "D_V"), ("dv", "D_V"), ("probe", "train")):
            progress = row if key == "formats" else {"step": row.get("step")}
            for fmt, rates in row.get(key, {}).items():
                if fmt in FORMATS:
                    gates.append(
                        [
                            job_id,
                            fmt,
                            *_numbers(progress, gates[0][2:6]),
                            *_numbers(rates, gates[0][6:-1]),
                            panel,
                        ]
                    )
    for p in sorted((root / "frames").glob("*.json")):
        row = _optional(p)
        for panel in ("matched", "dev4", "fresh", "dv"):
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
    if (folder / "runs").is_symlink():
        raise ValueError("Redirected development runs")
    jobs = [
        [
            "id",
            "done",
            "resume_stage",
            "resume_step",
            "peak_mib",
            "seconds",
            "restarts",
            "warm_done",
        ]
    ]
    gates = [
        [
            "id",
            "format",
            "step",
            "minimum",
            "streak",
            "passed",
            "views",
            "src",
            "dst",
            "bind",
            "binding_ce",
            "hits",
            "questions",
            "panel",
        ]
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
            "binding_ce",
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
    counts = {"W": 0, "V": 0}
    for phase in ("W", "V", "VP"):
        for job in specs(phase):
            name = job["id"]
            root = folder / "runs" / name
            if not root.is_dir() or root.is_symlink():
                continue
            resume = _optional(root / "resume.json")
            done = _optional(root / "done.json")
            warm = _optional(root / "warm-done.json") if phase == "V" else done
            counts[phase] = counts.get(phase, 0) + bool(done)
            if phase == "V" and warm:
                counts["V warm-up"] = counts.get("V warm-up", 0) + 1
            peak, seconds, restarts = _events(root / "train.jsonl", name, train)
            jobs.append(
                [
                    name,
                    bool(done),
                    *_numbers(resume, ("stage", "step")),
                    peak,
                    seconds,
                    restarts,
                    bool(warm),
                ]
            )
            _series(root, job, gates, curves)
    return counts, {
        k: _csv(v)
        for k, v in (
            ("jobs.csv", jobs),
            ("gates.csv", gates),
            ("curves.csv", curves),
            ("train.csv", train),
        )
    }


def _windows(files):
    """Summarize all W candidates and report V separately from the C decision."""
    w = json.loads(files.get("W-selection.json", b"{}"))
    v = json.loads(files.get("V-warm.json", b"{}"))
    lines = []
    if not w.get("candidates"):
        return lines
    lines.extend(["", "## Common warm-up window", ""])
    rows = [
        [
            "wd",
            "tau",
            "eligible",
            "a_pass",
            "b_pass",
            "below_95",
            "drop_exceeded",
            "high_exempt",
            *FORMATS,
        ]
    ]
    for c in w["candidates"]:
        rows.append(
            [
                c["wd"],
                c["tau"],
                c["eligible"],
                c["a_pass"],
                c["b_pass"],
                *(sum(r[k] for r in c["details"]) for k in rows[0][5:8]),
                *(c["b_by_format"][f] for f in FORMATS),
            ]
        )
    files["W-windows.csv"] = _csv(rows)
    lines += [
        "W requires 30/32 mixed and 30/32 single-format passes, with at least 3/4 in each cell.",
        "W-windows.csv separates missed 95% frames, excessive drops and high-score exemptions. "
        "Failure flags can overlap. W-selection.json identifies individual runs.",
    ]
    if w["tau"] is None:
        lines += ["", "No common window qualified. V was skipped."]
        for wd in sorted({c["wd"] for c in w["candidates"]}):
            group = [c for c in w["candidates"] if c["wd"] == wd]
            best = max(group, key=lambda c: c["b_pass"])
            fails = [f for f, n in best["b_by_format"].items() if n < 3]
            fails += [k for k, n in best["a_by_cell"].items() if n < 3]
            flags = [sum(r[k] for r in best["details"]) for k in ("below_95", "drop_exceeded")]
            lines.append(
                f"- wd {wd}, best B count at {best['tau']:,} steps. "
                f"A {best['a_pass']}/32, B {best['b_pass']}/32. "
                f"Below 95% in {flags[0]}, excessive drop in {flags[1]}. "
                f"Cells below 3/4 include {', '.join(fails) or 'none'}."
            )
        return lines
    chosen = next((c for c in w["candidates"] if (c["wd"], c["tau"]) == (w["wd"], w["tau"])), None)
    if not chosen or not chosen["eligible"]:
        raise ValueError("W selection is missing or ineligible")
    lines += [
        "",
        f"Selected wd {w['wd']} and τ = {w['tau']:,} updates. "
        f"A passed {chosen['a_pass']}/32 and B passed {chosen['b_pass']}/32.",
    ]
    if not v:
        return lines
    review = json.loads(files["V-review.json"])
    if (
        v["wd"] != w["wd"]
        or v["tau"] != w["tau"]
        or review["tau"] != w["tau"]
        or not v["approved"]
        and (review["jobs"] or review["review_eligible"])
    ):
        raise ValueError("V review is inconsistent with the warm-up decision")
    counts = v["counts"]
    lines += [
        "",
        "## V warm-up on independent groups",
        "",
        f"- Mixed A passed {counts['a_pass']}/16 across {counts['a_cells']}/8 cells.",
        f"- Single-format B passed {counts['b_pass']}/16 across {counts['b_cells']}/8 formats. "
        f"The lowest double-hit rate at τ was {counts['b_min']:.2%}.",
        "- Each needs 15/16 passes and complete coverage. Every B run must reach 92% at τ.",
    ]
    if not v["approved"]:
        failed = ", ".join(k for k, ok in v["checks"].items() if not ok)
        lines += ["", f"Joint training was skipped. Failed checks include {failed}."]
    lines += [
        "",
        "## Shared parent at τ",
        "",
        "Each format receives 1/8 of the mixed warm-up. These minima inform the C decision "
        "without changing W selection or V eligibility.",
        "",
        "| Format | W minimum (seed) | V minimum (seed) | Overall minimum |",
        "|---|---:|---:|---:|",
    ]
    for fmt in FORMATS:
        w_min, v_min = [r["c_parent"]["minimum"][fmt] for r in (w, v)]
        w_seed, v_seed = [r["c_parent"]["worst_seed"][fmt] for r in (w, v)]
        value = min(w_min, v_min)
        overall = f"**{value:.2%} (<90%)**" if value < 0.9 else f"{value:.2%}"
        lines.append(f"| {fmt} | {w_min:.2%} ({w_seed}) | {v_min:.2%} ({v_seed}) | {overall} |")
    return lines


def _summary(status, phase, reason, counts, selection, review, preflight, windows):
    lines = ["# CI-RASP development review", "", f"**{status}** · {phase}", ""]
    if reason:
        lines.extend([reason, ""])
    if isinstance(preflight.get("wall_seconds"), (int, float)):
        lines.append(f"Elapsed wall time was {preflight['wall_seconds']/3600:.2f} hours.")
    if counts:
        lines.append(f"Completed jobs include {counts['W']} in W and {counts['V']} in V.")
    if windows:
        lines += windows
    elif "selected_wd" in selection:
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
            (
                "Retention requires 30/32 jobs across all 16 cells. Stability requires 28/32."
                if windows
                else "Eligibility requires 30 of 32 jobs and all 16 cells for each of the first two checks."
            ),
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
    if not folder.is_absolute() or folder.is_symlink():
        raise ValueError("Use the absolute, unredirected development folder")
    preflight = _public(_optional(folder / "preflight.json"))
    files = {}
    selection, review = {}, {}
    if status != "STOPPED":
        receipt = upstream(folder, "development")
        for name in _aggregates(receipt):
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
            files.update(_partial(folder))
            selection = json.loads(files.get("W-selection.json", b"{}"))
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
    files["summary.md"] = _summary(
        status, phase, reason, counts, selection, review, preflight, _windows(files)
    )
    return _archive(folder, status, files)
