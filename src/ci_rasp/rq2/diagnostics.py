"""Training-only summaries. No test data and no outcome-dependent stopping."""

import csv
from collections import defaultdict
from io import StringIO
import json
from statistics import mean, median

from ..formats import FORMATS
from ..matrix import jobs, STAGES
from ..scoring import stability, frames
from ..storage import atomic, read, write
from .windows import fixed
from .costs import training_record


def _intervals(root):
    """Use full 8k windows including evaluation; a replay replaces the earlier event."""
    path = root / "train.jsonl"
    if not path.is_file():
        return []
    marks = {}
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("event") in ("gate", "frame") and row["step"] % 8000 == 0:
            marks[row["step"]] = row["seconds"]
    return [
        (v - marks[t - 8000]) / 8
        for t, v in marks.items()
        if t - 8000 in marks and v > marks[t - 8000]
    ]


def estimate(folder):
    """Estimate only measured cells. Give a full ETA once every outstanding cell is timed."""
    samples = defaultdict(list)
    pending = []
    for phase in STAGES:
        for j in jobs(phase):
            path = folder / "runs" / j["id"]
            cell = (phase, j["depth"], j["pe"], j["fmt"])
            samples[cell].extend(_intervals(path))
            if (path / "done.json").exists():
                continue
            cursor = path / "resume.json"
            step = read(cursor)["step"] if cursor.exists() else 0
            pending.append((cell, j["warm_steps"] + j["joint_steps"] - step))
    times = {k: median(v) for k, v in samples.items() if v}
    remaining = [n * times[k] / 1000 for k, n in pending if k in times]
    missing = {k for k, n in pending if k not in times and n}
    return dict(
        timed_cells=len(times),
        untimed_pending_cells=len(missing),
        training_hours_left=(
            None
            if missing
            else round(max(sum(remaining) / 4, max(remaining, default=0)) / 3600, 2)
        ),
        excludes="preflight, independent scoring and queue overhead",
    )


def _csv(path, rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, out.getvalue())


def _parents(folder, j, stats, series):
    hist = {f: {} for f in FORMATS}
    for t in range(1000, 24001, 1000):
        g = read(folder / "gates" / f"{t:06d}.json")
        if g["step"] != t:
            raise ValueError("Wrong binding frame")
        for f in FORMATS:
            r, probe = g["formats"][f], g["probe"][f]
            if r["questions"] != 8000 or r["bind"] != r["hits"] / 8000:
                raise ValueError("Invalid binding denominator")
            hist[f][t] = r["hits"]
            series.append(
                dict(
                    id=j["id"],
                    step=t,
                    format=f,
                    src=r["src"],
                    dst=r["dst"],
                    bind=r["bind"],
                    ce=r["binding_ce"],
                    train=probe["bind"],
                    gap=probe["bind"] - r["bind"],
                )
            )
    for f, counts in hist.items():
        q = fixed(counts, 24000)
        observed = stats["by_format"][f]
        if (
            q["status"] != observed["gate_status"]
            or stats["gate_rates"][f] != counts[24000] / 8000
        ):
            raise ValueError("Binding summary differs from per-format counts")
        yield dict(
            id=j["id"],
            format=f,
            gate_step=24000,
            gate_status=q["status"],
            gate_bind=stats["gate_rates"][f],
            first_pass=q["first_pass"],
            drop=q["drop"],
            train_gap=observed["train_gap"],
            below_90=counts[24000] < 7200,
        )


def _joint(folder, j, series, cross, controls):
    mixed = j["phase"] == "A"
    active = FORMATS if mixed else (j["fmt"],)
    curves = {f: {} for f in active}
    for t in range(0, 128001, 2000) if mixed else frames():
        row = read(folder / "frames" / f"{t:06d}.json")
        if row["step"] != t:
            raise ValueError("Wrong joint frame")
        names = ["matched", "dev4"]
        if not mixed or t % 4000 == 0:
            names.append("fresh")
        if t in (0, 2000, 4000, 8000, 16000, 112000, 120000, 128000):
            names.append("dv")
        if not mixed and t in (0, 8000, 32000, 64000, 128000):
            names.append("cross_fresh")
        for panel in names:
            expected = FORMATS if panel == "cross_fresh" else active
            if set(row[panel]) != set(expected):
                raise ValueError(f"Missing {panel} measurements")
            for f, r in row[panel].items():
                if panel == "fresh":
                    curves[f][t] = r["J"]
                if panel == "cross_fresh":
                    cross[j["seed"], j["depth"], t, j["fmt"], f] = r["J"]
                series.append(
                    dict(
                        id=j["id"],
                        step=t,
                        format=f,
                        panel=panel,
                        **{
                            k: r.get(k)
                            for k in (
                                "views",
                                "src",
                                "dst",
                                "bind",
                                "J",
                                "acc",
                                "final_rms",
                                "common_rms",
                                "binding_ce",
                            )
                        },
                    )
                )
    controls[j["id"]] = row["controls"]
    if mixed:
        curves["mix"] = {t: mean(curves[f][t] for f in active) for t in curves[active[0]]}
    for f, scores in curves.items():
        spacing = 4000 if mixed else 2000
        trend = stability(scores, 128000, spacing)
        # These evenly spaced observations are centred at 112k. Report J per 1k updates.
        x = {t: (t - 112000) / 1000 for t in scores if 96000 <= t <= 128000}
        slope = sum(u * scores[t] for t, u in x.items()) / sum(u * u for u in x.values())
        direction = (
            "flat" if trend["within_two_pp"] else ("rising" if trend["drift"] > 0 else "falling")
        )
        yield dict(
            id=j["id"],
            format=f,
            final_J=scores[128000],
            **trend,
            direction=direction,
            slope_per_1k=slope,
            delta_last_16k=scores[128000] - scores[112000],
            mean_last_16k=mean(v for t, v in scores.items() if t > 112000),
        )


def _contrasts(cross):
    for seed, depth, t in sorted({k[:3] for k in cross}):
        for f, g in (("N", "H"), ("H", "A"), ("JI", "JF"), ("H", "MD")):
            ff, fg, gf, gg = (
                cross[seed, depth, t, u, v] for u, v in ((f, f), (f, g), (g, f), (g, g))
            )
            yield dict(
                seed=seed,
                depth=depth,
                step=t,
                f=f,
                g=g,
                ff=ff,
                fg=fg,
                gf=gf,
                gg=gg,
                training=(ff - gf + fg - gg) / 2,
                reading=(ff - fg + gf - gg) / 2,
                specialization=(ff - fg) - (gf - gg),
            )


TABLES = (
    "jobs.csv",
    "warm.csv",
    "gates.csv",
    "curves.csv",
    "stability.csv",
    "cross_fresh.csv",
    "controls.json",
)


def summarize_training(folder, tasks):
    warm, gates, curves, stable, resources = [], [], [], [], []
    cross, controls = {}, {}
    for j in tasks:
        root = folder / "runs" / j["id"]
        done = read(root / "done.json")
        stats = done["stats"]
        timings = _intervals(root)
        resources.append(
            dict(
                id=j["id"],
                seed=j["seed"],
                depth=j["depth"],
                pe=j["pe"],
                fmt=j["fmt"],
                parent=j.get("parent_id"),
                stage1_sha256=stats["stage1_sha256"],
                seconds=stats["wall_seconds"],
                peak_mib=stats["peak_mib"],
                median_ms=median(timings) if timings else None,
                updates=j["joint_steps"] + j["warm_steps"],
                actual_tokens=stats["token_totals"]["1" if j["phase"] == "P" else "2"],
            )
        )
        if j["phase"] == "P":
            warm.extend(_parents(root, j, stats, gates))
        else:
            parent = read(folder / "runs" / j["parent_id"] / "done.json")
            training_record(j, done, parent)
            stable.extend(_joint(root, j, curves, cross, controls))
    for name, rows in zip(
        TABLES[:-1], (resources, warm, gates, curves, stable, list(_contrasts(cross))), strict=True
    ):
        _csv(folder / name, rows)
    write(folder / "controls.json", controls)
    return [folder / name for name in TABLES]
