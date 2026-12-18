"""Reconstruct RQ2 promotion from the completed W and V development records."""

from pathlib import Path

from .matrix import jobs
from .policy import release_id, study
from .scoring import FORMATS, choose_warm, frames, gate, stability
from .storage import fingerprint, read, sha
from .study import upstream


# These values must agree with choose_warm, gate, stability and the frozen protocol.
PROMOTION = dict(
    w_min_pass=60,
    w_min_per_cell=3,
    v_min_pass=30,
    v_min_retained=30,
    v_min_per_cell=1,
    v_min_stable=28,
    max_abs_drift=0.02,
    window_steps=16000,
)


def _panel(panel, active, size, metric):
    if set(panel) != active or any(row["views"] != size for row in panel.values()):
        raise ValueError("Missing formats or incorrect development panel size")
    rates = {fmt: row[metric] for fmt, row in panel.items()}
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in rates.values()):
        raise ValueError("Invalid development rate")
    return rates


def _warm(job, stats, record, active, sizes):
    series = {}
    streak = 0
    last = stats["gate_step"]
    if last not in range(2000, 24001, 1000):
        raise ValueError("Invalid binding checkpoint")
    for step in range(1000, last + 1, 1000):
        row = record("gates", step)
        rates = _panel(row["formats"], active, sizes["dev"], "bind")
        series[step] = rates
        minimum = min(rates.values())
        streak = streak + 1 if minimum >= 0.95 else 0
        if (
            row["minimum"] != minimum
            or row["streak"] != streak
            or row["passed"] is not (streak >= 2)
        ):
            raise ValueError("Gate counters disagree with binding measurements")
    first, status = gate(series, job["fmt"])
    if (
        first != last
        or status != stats["gate_status"]
        or series[first] != stats["gate_rates"]
        or min(series[first].values()) != stats["gate_min"]
    ):
        raise ValueError("Warm-up completion differs from first qualifying checkpoint or cap")
    return first, status, stats["gate_min"]


def _v_row(job, status, record, active, sizes):
    end = job["joint_steps"]
    mixed = job["fmt"] == "mix"
    spacing = 4000 if mixed else 2000
    series = {}
    retained = True
    for step in range(0, end + 1, 2000) if mixed else frames(end):
        frame = record("frames", step)
        full = step % 8000 == 0
        if frame["matched_full"] is not full:
            raise ValueError("Unexpected matched-panel schedule")
        _panel(frame["dev4"], active, sizes["dev4"], "J")
        rates = _panel(frame["matched"], active, sizes["dev"] if full else 160, "bind")
        if step in (end - 16000, end - 8000, end):
            retained &= min(rates.values()) >= 0.95
        if not mixed or step % spacing == 0:
            fresh = _panel(frame["fresh"], active, sizes["fresh"], "J")
            series[step] = sum(fresh.values()) / len(fresh)
    return dict(
        id=job["id"],
        cell=job["id"].split("-", 1)[1],
        gate=status == "PASS",
        retained=retained,
        **stability(series, end, spacing),
    )


def _evidence(dev, files, release, sizes, phase, wd=None):
    expected = list(jobs(phase, wd))
    for job in expected:
        job["signature"] = fingerprint([job, files["banks/manifest.json"], release])
    if len(expected) != {"W": 128, "V": 32}[phase] or read(dev / f"{phase}-jobs.json") != expected:
        raise ValueError(f"Incorrect paired {phase} matrix or development identity")
    for job in expected:
        run = f"runs/{job['id']}/"
        if run + "done.json" not in files:
            raise ValueError("Missing development job receipt")
        done = read(dev / run / "done.json")
        stats = done["stats"]
        if (
            done["signature"] != job["signature"]
            or stats["job"] != job["id"]
            or stats["joint_steps"] != job["joint_steps"]
        ):
            raise ValueError("Job completion mismatch")

        def record(kind, step):
            name = f"{kind}/{step:06d}.json"
            if run + name not in files or files[run + name] != done["snapshots"].get(name):
                raise ValueError("Missing or unverified development frame")
            row = read(dev / run / name)
            if row["step"] != step:
                raise ValueError("Frame step mismatch")
            return row

        active = set(FORMATS) if job["fmt"] == "mix" else {job["fmt"]}
        warm = _warm(job, stats, record, active, sizes)
        yield job, warm if phase == "W" else _v_row(job, warm[1], record, active, sizes)


def _checks(rows):
    counts = {}
    checks = {}
    for field, minimum in (
        ("gate", PROMOTION["v_min_pass"]),
        ("retained", PROMOTION["v_min_retained"]),
    ):
        passed = [r for r in rows if r[field]]
        counts[field] = len(passed)
        counts[field + "_cells"] = len({r["cell"] for r in passed})
        checks[field] = len(passed) >= minimum and counts[field + "_cells"] == 16
    counts["stable"] = sum(r["within_two_pp"] for r in rows)
    checks["stable"] = counts["stable"] >= PROMOTION["v_min_stable"]
    return checks, counts


def decide(dev: Path) -> dict:
    """Return an aggregate decision. A broken record raises before any promotion."""
    cfg = study()
    release = release_id()
    receipt = upstream(dev, "development")
    files = receipt["files"]
    required = {
        "banks/manifest.json",
        "W-jobs.json",
        "V-jobs.json",
        "W-selection.json",
        "V-review.json",
        "warm.csv",
        "controls.json",
    }
    if cfg["promotion"] != PROMOTION or read(dev / "identity.json")["release"] != release:
        raise ValueError("Unknown promotion policy or development release")
    if not required.issubset(files):
        raise ValueError("Incomplete development receipt")
    candidates = {0.1: {}, 0.3: {}}
    for job, warm in _evidence(dev, files, release, cfg["data"], "W"):
        cell = (job["depth"], job["pe"], job["fmt"])
        candidates[job["wd"]][cell, job["block"]] = warm
    wd = choose_warm(candidates)
    if wd is None or wd != receipt["wd"] or wd != read(dev / "W-selection.json")["selected_wd"]:
        raise ValueError("V requires the eligible global W selection")
    rows = [row for _, row in _evidence(dev, files, release, cfg["data"], "V", wd)]
    checks, counts = _checks(rows)
    review = read(dev / "V-review.json")
    eligible = checks["gate"] and checks["retained"]
    if (
        rows != review["jobs"]
        or review["review_eligible"] is not eligible
        or receipt["review_eligible"] is not eligible
    ):
        raise ValueError("V review disagrees with the original development measures")
    counts["w_pass"] = sum(status == "PASS" for _, status, _ in candidates[wd].values())
    return dict(
        approved=all(checks.values()),
        wd=wd,
        development_sha256=sha(dev / "complete.json"),
        checks=dict(warm=True, **checks),
        counts=counts,
        reasons=[key for key, passed in checks.items() if not passed],
    )
