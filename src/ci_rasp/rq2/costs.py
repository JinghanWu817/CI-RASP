"""Descriptive fixed-budget and paired C diagnostics. No selection or refitting."""

from statistics import mean

from ..scoring import FORMATS, frames, rules, score
from .windows import WINDOWS

STATUSES = ("PASS_FIXED", "BELOW_GATE_FIXED", "UNSTABLE_FIXED")
RETENTION_STEPS = ("0", "2000", "4000", "8000", "16000", "112000", "120000", "128000")


def fixed_budget(curve, tau):
    """Joint J through total step 128k. The first CI measurement is at total step tau."""
    grid = frames()
    if type(tau) is not int or tau not in WINDOWS:
        raise ValueError("Invalid fixed warm-up duration")
    if set(curve) != set(grid) or not all(0 <= v <= 1 for v in curve.values()):
        raise ValueError("Expected all 68 joint observations")
    end = 128000 - tau
    area = 0.0
    for left, right in zip(grid, grid[1:]):
        width = min(right, end) - left
        value = curve[left] + (curve[right] - curve[left]) * width / (right - left)
        area += (curve[left] + value) * width / 2
        if right >= end:
            return dict(joint_steps=end, J=value, auc=area / end)


def annotate(row, curve, job, done):
    """Join the score curve with the signed training record. Keep every assigned job."""
    fmt, tau = job["fmt"], job["tau"]
    stats = done["stats"]
    rate = stats["gate_rates"][fmt]
    final = stats["final_bind"][fmt]
    status = stats["gate_status"]
    first = stats["first_pass"]
    fork = job["phase"] == "C"
    retained = stats.get("retention", {})
    if set(retained) != set(RETENTION_STEPS) or not all(0 <= v <= 1 for v in retained.values()):
        raise ValueError("Missing or invalid D_V retention measurements")
    unstable = stats["below_95"] or stats["drop_exceeded"]
    if (
        done["signature"] != job["signature"]
        or stats["job"] != job["id"]
        or stats["gate_step"] != tau
        or stats["joint_steps"] != job["joint_steps"]
        or job["joint_steps"] != 128000
        or job["phase"] not in ("B", "C")
        or job["warm_steps"] != (0 if fork else tau)
        or status not in STATUSES
        or (status == "UNSTABLE_FIXED") != (rate >= 0.95 and unstable)
        or (status == "PASS_FIXED" and (first is None or first >= tau))
        or (status == "BELOW_GATE_FIXED") != (rate < 0.95)
        or (first is not None and first not in range(2000, tau + 1, 1000))
        or not 0 <= rate <= 1
        or not 0 <= final <= 1
        or not 0 <= stats["drop"] <= 1
        or not -1 <= stats["train_gap"] <= 1
    ):
        raise ValueError("Invalid fixed warm-up record")
    if fork:
        if (
            job["parent_id"] != f"P{job['block']+1:02d}-L4-rope-mix"
            or job["parent_sha256"] != stats["parent_sha256"]
            or job["parent_sha256"] != stats["stage1_sha256"]
        ):
            raise ValueError("Wrong shared parent in C record")
        row["parent_id"] = job["parent_id"]
    row.update(
        block=job["block"],
        gate_step=tau,
        first_pass=first,
        gate_status=status,
        gate_bind=rate,
        drop=stats["drop"],
        train_gap=stats["train_gap"],
        final_bind=final,
        retention=retained,
        retained_late=all(retained[k] >= 0.95 for k in RETENTION_STEPS[-3:]),
        job_examples=64 * (job["warm_steps"] + job["joint_steps"]),
        warm_examples=64 * tau,
        warm_examples_in_format=(8 if fork else 64) * tau,
        joint_examples=64 * job["joint_steps"],
        total_examples=64 * (tau + job["joint_steps"]),
        warm_tokens=stats["token_totals"]["1"],
        joint_tokens=stats["token_totals"]["2"],
        warm_padding=stats["padding_totals"]["1"],
        joint_padding=stats["padding_totals"]["2"],
        job_seconds=stats["wall_seconds"],
        fixed_budget=fixed_budget(curve, tau),
    )
    if "peak_mib" in stats:
        row["peak_mib"] = stats["peak_mib"]
    # Right-censored runs include the warm-up and retain the same censor flag.
    for event in (row, row["threshold35"]):
        event["total_restricted_examples"] = row["warm_examples"] + event["restricted_examples"]


def _groups(records, blocks):
    """One row per format and block, irrespective of the order of evaluation."""
    groups = [{} for _ in range(blocks)]
    for row in records:
        i, f = row["block"], row["format"]
        if i not in range(blocks) or f in groups[i]:
            raise ValueError("Unpaired or duplicate single-format observation")
        groups[i][f] = row
    if any(set(g) != set(FORMATS) for g in groups):
        raise ValueError("Incomplete single-format block")
    return groups


def _audit(groups):
    out = {}
    for fmt in FORMATS:
        rows = [g[fmt] for g in groups]
        out[fmt] = dict(
            n=len(rows),
            status_counts={k: sum(r["gate_status"] == k for r in rows) for k in STATUSES},
            min_gate_bind=min(r["gate_bind"] for r in rows),
            mean_retention={k: mean(r["retention"][k] for r in rows) for k in RETENTION_STEPS},
            retained_late=sum(r["retained_late"] for r in rows),
            mean_final_bind=mean(r["final_bind"] for r in rows),
            final_at_95=sum(r["final_bind"] >= 0.95 for r in rows),
            censor50=sum(r["censored"] for r in rows),
            censor35=sum(r["threshold35"]["censored"] for r in rows),
        )
    return out


def _shared_cost(groups):
    """Physical inputs charge P once per block. Logical exposure includes P in every branch."""
    parents = {}
    branches = []
    for group in groups:
        for row in group.values():
            prefix = {key: row["warm_" + key] for key in ("examples", "tokens", "padding")}
            if parents.setdefault(row["parent_id"], prefix) != prefix:
                raise ValueError("Inconsistent shared parent costs")
            branches.append(row)
    if len(parents) != len(groups):
        raise ValueError("Unpaired C parents")
    physical, logical = {}, {}
    for key in ("examples", "tokens", "padding"):
        joint = sum(r["joint_" + key] for r in branches)
        physical[key] = joint + sum(p[key] for p in parents.values())
        logical[key] = joint + sum(r["warm_" + key] for r in branches)
    return dict(
        parents=parents,
        physical=physical,
        logical=logical,
        branch_seconds_excluding_parents=sum(r["job_seconds"] for r in branches),
    )


def _ranked(register, group):
    values = {f: group[f]["auc"] for f in FORMATS}
    point, margins = score(register, values, "RoPE")
    # Equal areas have the same rank.
    ranks = {f: 1 + sum(x > y + 1e-9 for x in values.values()) for f, y in values.items()}
    directions = {
        k: "tie" if abs(v) <= 1e-9 else "hit" if v > 0 else "miss" for k, v in margins.items()
    }
    return dict(
        G=point["gap"],
        hits=point["hits"],
        auc=values,
        rank=ranks,
        margins=margins,
        directions=directions,
    )


def _common_pass(groups, register):
    """Descriptive only. A seed stays paired across all eight formats."""
    kept = [
        i
        for i, g in enumerate(groups)
        if all(r["gate_status"] == "PASS_FIXED" for r in g.values())
    ]
    result = dict(blocks=kept, n=len(kept), assigned=len(groups), point=None)
    if kept:
        values = {f: mean(groups[i][f]["auc"] for i in kept) for f in FORMATS}
        result["point"] = score(register, values, "RoPE")[0]
    return result


def report(b_rows, c_rows, blocks):
    """Secondary estimates. C pairs only with B blocks 0–5 and has no primary test."""
    if len({r["gate_step"] for r in b_rows + c_rows}) != 1:
        raise ValueError("Unequal fixed warm-up budgets")
    register = rules()
    b = _groups(b_rows, blocks)
    budget = {}
    for metric in ("auc", "J"):
        values = {f: mean(g[f]["fixed_budget"][metric] for g in b) for f in FORMATS}
        point, margins = score(register, values, "RoPE")
        budget[metric] = dict(formats=values, point=point, margins=margins)
    result = dict(
        tau=b_rows[0]["gate_step"],
        total_examples=b_rows[0]["total_examples"],
        B=_audit(b),
        common_pass_B=_common_pass(b, register),
        budget_128k=budget,
    )
    if c_rows:
        c = _groups(c_rows, 6)
        pairs = []
        for i, group in enumerate(c):
            left, right = _ranked(register, b[i]), _ranked(register, group)
            delta = right["G"] - left["G"]
            changes = {
                k: [v, right["directions"][k]]
                for k, v in left["directions"].items()
                if v != right["directions"][k]
            }
            pairs.append(dict(block=i, B=left, C=right, delta_G=delta, changed_directions=changes))
        result["C"] = dict(
            audit=_audit(c),
            common_pass_C=_common_pass(c, register),
            costs=_shared_cost(c),
            rows=c_rows,
            paired=pairs,
            mean_delta_G=mean(x["delta_G"] for x in pairs),
        )
    return result


def markdown(result):
    area = result["budget_128k"]["auc"]["point"]
    lines = [
        "",
        "## Single-format warm-up and cost",
        "",
        f"Each B run has {result['tau']:,} binding steps and {result['total_examples']:,} "
        "total question presentations. The primary area uses all 128k joint steps.",
        f"At 128k total steps the truncated joint area gives {area['hits']}/20 hits "
        f"and a mean oriented gap of {area['gap']:.4f}.",
        "The area starts with the first joint observation. The sensitivity analysis "
        "uses linear interpolation at its endpoint.",
        "",
        "| Format | Pass | Below 95% | Unstable | Min binding | Late D_V ≥95% | Final matched ≥95% | B2 censored at 50% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f, audit in result["B"].items():
        passed, below, unstable = (audit["status_counts"][k] for k in STATUSES)
        lines.append(
            f"| {f} | {passed} | {below} | {unstable} | {audit['min_gate_bind']:.2%} "
            f"| {audit['retained_late']}/{audit['n']} | {audit['final_at_95']}/{audit['n']} | {audit['censor50']} |"
        )
    lines += [
        "",
        f"All eight learners passed at the switch in {result['common_pass_B']['n']}/{result['common_pass_B']['assigned']} B blocks. "
        "Scores for this subset are descriptive. The primary analysis includes all assigned blocks.",
        "",
        "Late D_V requires 95% at all three checks at 112k, 120k and 128k. "
        "In secondary.json, B2 reports restricted_examples for joint training and "
        "total_restricted_examples including warm-up. The same censor flag covers both.",
    ]
    if "C" in result:
        c = result["C"]
        lines += [
            "",
            "## Shared warm-up sensitivity",
            "",
            f"Mean C − B gap over six paired blocks is {c['mean_delta_G']:.4f}. "
            f"Counting each parent once gives {c['costs']['physical']['examples']:,} actual training "
            f"examples. Counting its full prefix in each branch gives {c['costs']['logical']['examples']:,} "
            "logical exposures. C branch times exclude parent jobs. For total device time, add the six "
            "parent times once from their training records.",
            "",
            "| Block | B gap | C gap | C − B | Changed directions (including ties) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for p in c["paired"]:
            lines.append(
                f"| {p['block']} | {p['B']['G']:.4f} | {p['C']['G']:.4f} "
                f"| {p['delta_G']:.4f} | {len(p['changed_directions'])}/20 |"
            )
    return lines
