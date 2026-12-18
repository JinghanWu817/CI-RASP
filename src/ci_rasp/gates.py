"""Reconstruct RQ2 promotion from the completed W and V development records."""

from pathlib import Path

from .matrix import jobs
from .policy import release_id, study
from .scoring import FORMATS, frames, stability
from .rq2 import windows as w
from .storage import fingerprint, read, sha
from .study import upstream


# Totals are checked in addition to the per-arm and per-cell rules in windows.py.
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


def _v_row(job, status, record, active, sizes):
    end = job["joint_steps"]
    mixed = job["fmt"] == "mix"
    spacing = 4000 if mixed else 2000
    series = {}
    retained = True
    binding = {}
    for step in range(0, end + 1, 2000) if mixed else frames(end):
        frame = record("frames", step)
        full = step % 8000 == 0
        if frame["matched_full"] is not full:
            raise ValueError("Unexpected matched-panel schedule")
        _panel(frame["dev4"], active, sizes["dev4"], "J")
        rates = _panel(frame["matched"], active, sizes["dev"] if full else 160, "bind")
        late = step in (end - 16000, end - 8000, end)
        if "tau" in job and (late or step in (0, 2000, 4000, 8000, 16000)):
            rates = _panel(frame["dv"], active, 1000, "bind")
            binding[str(step)] = rates
        if late:
            retained &= min(rates.values()) >= 0.95
        if not mixed or step % spacing == 0:
            fresh = _panel(frame["fresh"], active, sizes["fresh"], "J")
            series[step] = sum(fresh.values()) / len(fresh)
    diagnostics = {}
    if binding:
        early = [0, 2000, 4000, 8000, 16000]
        for f in sorted(active):
            trough = min(early, key=lambda t: binding[str(t)][f])
            low = binding[str(trough)][f]
            rate = binding[str(end)][f]
            diagnostics[f] = dict(
                minimum_step=trough,
                minimum=low,
                final=rate,
                recovered_95=rate >= 0.95 if low < 0.95 else None,
            )
    return dict(
        id=job["id"],
        binding=binding,
        early_binding=diagnostics,
        cell=job["id"].split("-", 1)[1],
        gate=status == "PASS",
        retained=retained,
        **stability(series, end, spacing),
    )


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


DESIGN = dict(
    version="abc",
    panel_views=1000,
    w_min_per_arm=30,
    w_min_per_cell=3,
    stable_frames=3,
    min_hits=w.GATE,
    high_hits=w.HIGH,
    max_drop=160,
    high_max_drop=240,
    v_min_per_arm=15,
    v_b_floor=w.FLOOR,
    c_review_below=7200,
    c_seed_blocks=6,
    c_authorization="manual",
)


def validate_policy(cfg):
    train = cfg["training"]
    if (
        cfg["binding_design"] != DESIGN
        or cfg["promotion"] != PROMOTION
        or cfg["warm_steps"] != w.CAP
        or cfg["single_steps"] != 128000
        or cfg["mixed_steps"] != 128000
        or (train["gate_every"], train["gate_patience"], train["gate_rate"]) != (w.STEP, 2, 0.95)
        or tuple(cfg["seeds"]["W"]) != w.W_SEEDS
        or tuple(cfg["seeds"]["V"]) != w.V_SEEDS
        or (train["warm_peak"], train["decay_start"], train["warmup"], train["lr_floor"])
        != (0.0003, 12000, 500, 0.00003)
    ):
        raise ValueError("Unknown binding design or promotion policy")


def _evidence(dev, release, phase, wd=None, tau=None, *, files=None, joint=False):
    expected = list(jobs(phase, wd, tau))
    bank = sha(dev / "banks/manifest.json")
    for job in expected:
        job["signature"] = fingerprint([job, bank, release])
    if (
        len(expected) != {"W": 128, "V": 32, "VP": 2}[phase]
        or read(dev / f"{phase}-jobs.json") != expected
    ):
        raise ValueError(f"Incorrect paired {phase} matrix or development identity")
    for job in expected:
        run = f"runs/{job['id']}/"
        path = run + ("warm-done.json" if phase == "V" and not joint else "done.json")
        if files is not None and path not in files:
            raise ValueError("Missing development job receipt")
        done = read(dev / path)
        stats = done["stats"]
        if (
            done["signature"] != job["signature"]
            or stats["job"] != job["id"]
            or stats["joint_steps"] != (job["joint_steps"] if joint else 0)
            or stats["stage1_sha256"] != done["snapshots"]["stage1.pt"]
        ):
            raise ValueError("Job completion mismatch")
        if joint:
            prior = read(dev / run / "warm-done.json")
            if any(
                prior["stats"][k] != stats[k]
                for k in ("gate_step", "gate_status", "gate_rates", "stage1_sha256")
            ):
                raise ValueError("V did not use its accepted checkpoint")

        def record(kind, step):
            key = f"{kind}/{step:06d}.json"
            path = dev / run / key
            actual = sha(path) if files is None else files.get(run + key)
            if not actual or actual != done["snapshots"].get(key):
                raise ValueError("Missing or unverified development frame")
            row = read(path)
            if row["step"] != step:
                raise ValueError("Frame step mismatch")
            return row

        active = set(FORMATS) if job["fmt"] == "mix" else {job["fmt"]}
        if joint:
            yield job, record, active
            continue
        step = stats["gate_step"]
        if step not in range(2000, job["warm_steps"] + 1, 1000) or (
            job["mode"] != "dynamic" and step != job["warm_steps"]
        ):
            raise ValueError("Invalid warm-up duration")

        def hits(panel):
            _panel(panel, active, 1000, "bind")
            if any(
                r["questions"] != 8000 or r["bind"] != r["hits"] / 8000 for r in panel.values()
            ):
                raise ValueError("Inconsistent binding counts")
            return {f: r["hits"] for f, r in panel.items()}

        primary, dv = {}, {}
        streak = 0
        for t in range(1000, step + 1, 1000):
            row = record("gates", t)
            primary[t] = hits(row["formats"])
            hits(row["probe"])
            minimum = min(primary[t].values()) / 8000
            streak = streak + 1 if minimum >= 0.95 else 0
            if (
                row["minimum"] != minimum
                or row["streak"] != streak
                or row["passed"] is not (streak >= 2)
            ):
                raise ValueError("Inconsistent gate counters")
            if phase == "V" and job["fmt"] == "mix":
                dv[t] = hits(row["dv"])
        if stats["gate_min"] != minimum or stats["gate_rates"] != {
            f: n / 8000 for f, n in primary[step].items()
        }:
            raise ValueError("Inconsistent gate endpoint")
        if phase == "V":
            yield (job, primary, dv) if dv else (job, {}, primary)
        else:
            yield job, primary


def w_selection(dev, release, files=None):
    selection = w.select_w(_evidence(dev, release, "W", files=files))
    return dict(
        **selection,
        selected_wd=selection["wd"],
        schedule="prefix-24000",
        panels_sha256=sha(dev / "panels.json"),
    )


def v_warm(dev, release, wd, tau, files=None):
    warm = w.accept_v(_evidence(dev, release, "V", wd, tau, files=files), wd, tau)
    parents = w.parent_minima(_evidence(dev, release, "VP", wd, tau, files=files), tau)
    return dict(**warm, c_parent=parents)


def v_joint(dev, release, warm, files=None):
    passed = {(r["seed"], r.get("cell", r.get("fmt"))): r["passed"] for r in warm["details"]}
    rows = []
    for job, record, active in _evidence(
        dev, release, "V", warm["wd"], warm["tau"], files=files, joint=True
    ):
        key = f"L{job['depth']}-{job['pe']}" if job["fmt"] == "mix" else job["fmt"]
        status = "PASS" if passed[job["seed"], key] else "FAIL"
        rows.append(_v_row(job, status, record, active, study()["data"]))
    return rows


def decide(dev: Path) -> dict:
    """Reconstruct both decisions from verified panels before any formal run."""
    cfg = study()
    validate_policy(cfg)
    release = release_id()
    receipt = upstream(dev, "development")
    files = receipt["files"]
    required = {
        "banks/manifest.json",
        "panels.json",
        "W-jobs.json",
        "V-jobs.json",
        "VP-jobs.json",
        "W-selection.json",
        "V-review.json",
        "V-warm.json",
        "warm.csv",
        "controls.json",
    }
    if read(dev / "identity.json")["release"] != release or not required.issubset(files):
        raise ValueError("Incomplete or incompatible development receipt")
    select = w_selection(dev, release, files)
    wd, tau = select["wd"], select["tau"]
    if (
        not wd
        or wd != receipt["wd"]
        or tau != receipt["tau"]
        or select != read(dev / "W-selection.json")
    ):
        raise ValueError("V requires the original W selection")
    warm = v_warm(dev, release, wd, tau, files)
    if warm != read(dev / "V-warm.json"):
        raise ValueError("V warm review inconsistent")
    checks, counts = warm["checks"].copy(), warm["counts"].copy()
    rows = []
    if warm["approved"]:
        rows = v_joint(dev, release, warm, files)
        joint_checks, joint_counts = _checks(rows)
        checks.update(joint_checks)
        counts.update(joint_counts)
    elif any(path.startswith("runs/V0") and path.endswith("/done.json") for path in files):
        raise ValueError("Unexpected V joint jobs after failed first gate")
    review = read(dev / "V-review.json")
    eligible = all(checks.values())
    if (
        rows != review["jobs"]
        or review["tau"] != tau
        or review["review_eligible"] is not eligible
        or receipt["review_eligible"] is not eligible
    ):
        raise ValueError("V review disagrees with the original development measures")
    chosen = next(r for r in select["candidates"] if (r["wd"], r["tau"]) == (wd, tau))
    counts["w_pass"] = chosen["a_pass"] + chosen["b_pass"]
    parents = dict(W=select["c_parent"], V=warm["c_parent"])
    minimum = {f: min(r["minimum"][f] for r in parents.values()) for f in FORMATS}
    return dict(
        approved=eligible,
        wd=wd,
        tau=tau,
        development_sha256=sha(dev / "complete.json"),
        checks=dict(warm=True, **checks),
        counts=counts,
        reasons=[k for k, v in checks.items() if not v],
        c_parent=dict(
            **parents, minimum=minimum, below_90=[f for f, x in minimum.items() if x < 0.90]
        ),
    )
