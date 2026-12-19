"""Shared-prefix accounting and descriptive learning diagnostics for the fixed matrix."""

from math import isfinite
from statistics import mean

from ..policy import study
from ..scoring import FORMATS, frames, learning, rules, score

WARM, JOINT, BATCH = 24000, 128000, 64
STATUSES = ("PASS_FIXED", "BELOW_GATE_FIXED", "UNSTABLE_FIXED")
RETENTION_STEPS = ("0", "2000", "4000", "8000", "16000", "112000", "120000", "128000")


def _prefix(curve, end):
    return {t: curve[t] for t in frames(end)}


def fixed_budget(curve, tau):
    """The 128k total budget ends exactly at the observed 104k joint frame."""
    if type(tau) is not int or tau != WARM:
        raise ValueError("Invalid fixed warm-up duration")
    if set(curve) != set(frames()) or not all(0 <= v <= 1 for v in curve.values()):
        raise ValueError("Expected all 68 joint observations")
    end = JOINT - tau
    return dict(joint_steps=end, J=curve[end], auc=learning(_prefix(curve, end), end)["auc"])


def learning_record(curve):
    """Right-censor B2 at the last joint frame, preserving actual hits at that frame."""
    row = dict(
        **learning(curve),
        threshold35=learning(curve, threshold=0.35),
        early=learning(_prefix(curve, 32000), 32000)["auc"],
        J32k=curve[32000],
        midpoint_64k=dict(**learning(_prefix(curve, 64000), 64000), J=curve[64000]),
        initial=curve[0],
        final=curve[JOINT],
        fixed_budget=fixed_budget(curve, WARM),
        warm_examples_in_format=WARM * 8,
        joint_examples=JOINT * BATCH,
        total_examples=(WARM + JOINT) * BATCH,
    )
    for event in (row, row["threshold35"]):
        event["total_restricted_examples"] = WARM * BATCH + event["restricted_examples"]
    return row


def _rate(x):
    return type(x) in (int, float) and 0 <= x <= 1


def retention(values, fmt):
    """The mixed job has eight rates per time point. Each branch has one."""
    formats = FORMATS if fmt == "mix" else (fmt,)
    if set(values) != set(RETENTION_STEPS):
        raise ValueError("Missing retention frame")
    out = {}
    for f in formats:
        curve = {}
        for k in RETENTION_STEPS:
            v = values[k]
            if fmt == "mix":
                if not isinstance(v, dict) or set(v) != set(formats):
                    raise ValueError("Missing mixed retention format")
                v = v[f]
            if not _rate(v):
                raise ValueError("Invalid retention rate")
            curve[k] = v
        out[f] = dict(
            retention=curve, retained_late=all(curve[k] >= 0.95 for k in RETENTION_STEPS[-3:])
        )
    return out


def _gate(row, fmt):
    rate = row["gate_rates"][fmt]
    first = row["first_pass"]
    unstable = row["below_95"] or row["drop_exceeded"]
    status = "BELOW_GATE_FIXED" if rate < 0.95 else "UNSTABLE_FIXED" if unstable else "PASS_FIXED"
    if (
        row["gate_step"] != WARM
        or row["gate_status"] != status
        or not _rate(rate)
        or set(row["gate_rates"]) != {fmt}
        or (first is not None and first not in range(2000, WARM + 1, 1000))
        or (status == "PASS_FIXED" and (first is None or first >= WARM))
        or not _rate(row["drop"])
        or not -1 <= row["train_gap"] <= 1
    ):
        raise ValueError("Invalid fixed warm-up record")
    return dict(
        gate_status=status,
        gate_bind=rate,
        first_pass=first,
        drop=row["drop"],
        train_gap=row["train_gap"],
    )


def training_record(job, done, parent):
    """Check the exact parent and branch before joining physical and logical costs."""
    p, s = parent["stats"], done["stats"]
    digest = job["parent_sha256"]
    fmt = job["fmt"]
    mixed = fmt == "mix"
    formats = FORMATS if mixed else (fmt,)
    if (
        done["signature"] != job["signature"]
        or s["job"] != job["id"]
        or job["phase"] != ("A" if mixed else "B")
        or job["mode"] != "fork"
        or job["warm_steps"] != 0
        or job["tau"] != WARM
        or job["joint_steps"] != JOINT
        or s["joint_steps"] != JOINT
        or s["gate_step"] != WARM
        or p["job"] != job["parent_id"]
        or s["parent_id"] != job["parent_id"]
        or p["gate_step"] != WARM
        or p["joint_steps"] != 0
        or p["stage1_sha256"] != digest
        or s["parent_sha256"] != digest
        or s["stage1_sha256"] != digest
        or p["gate_status"] != "PARENT_FIXED"
        or set(p["by_format"]) != set(FORMATS)
        or set(s["final_bind"]) != set(formats)
        or not all(map(_rate, s["final_bind"].values()))
    ):
        raise ValueError("Training record differs from the assigned parent or branch")
    for key in ("token_totals", "padding_totals"):
        if (
            p[key]["2"] != 0
            or p[key]["1"] != s[key]["1"]
            or any(type(s[key][k]) is not int or s[key][k] < 0 for k in ("1", "2"))
        ):
            raise ValueError("Invalid shared parent costs")
    if not all(isfinite(r["wall_seconds"]) and r["wall_seconds"] >= 0 for r in (p, s)):
        raise ValueError("Invalid elapsed time")
    gates = {f: _gate(p["by_format"][f], f) for f in FORMATS}
    if p["gate_rates"] != {f: gates[f]["gate_bind"] for f in FORMATS} or p["gate_min"] != min(
        p["gate_rates"].values()
    ):
        raise ValueError("Parent gate rates disagree")
    if mixed:
        if any(s[k] != p[k] for k in ("by_format", "gate_status", "gate_rates", "gate_min")):
            raise ValueError("Mixed branch differs from parent")
    elif _gate(s, fmt) != gates[fmt]:
        raise ValueError("Single-format branch differs from parent")
    progress = retention(s["retention"], fmt)
    row = dict(
        job=job["id"],
        phase=job["phase"],
        block=job["block"],
        seed=job["seed"],
        depth=job["depth"],
        pe=job["pe"],
        format=fmt,
        parent_id=p["job"],
        gate_step=WARM,
        stable_parent=all(g["gate_status"] == "PASS_FIXED" for g in gates.values()),
        warm_examples=WARM * BATCH,
        warm_tokens=p["token_totals"]["1"],
        warm_padding=p["padding_totals"]["1"],
        warm_seconds=p["wall_seconds"],
        joint_examples=JOINT * BATCH,
        joint_tokens=s["token_totals"]["2"],
        joint_padding=s["padding_totals"]["2"],
        joint_seconds=s["wall_seconds"],
        peak_mib=s.get("peak_mib"),
    )
    detail = {f: dict(**gates[f], **progress[f], final_bind=s["final_bind"][f]) for f in formats}
    if mixed:
        row["by_format"] = detail
    else:
        row.update(detail[fmt])
    return row


def _groups(rows, blocks, formats):
    """Each seed has exactly one assigned job per format and depth."""
    groups = [{} for _ in range(blocks)]
    for row in rows:
        i, f = row["block"], row["format"]
        if i not in range(blocks) or f in groups[i]:
            raise ValueError("Unpaired or duplicate observations")
        groups[i][f] = row
    if any(set(g) != set(formats) for g in groups):
        raise ValueError("Incomplete paired observations")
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


def _subset(rows, rule):
    """A stable-only sensitivity estimate never replaces an assigned observation."""
    kept = [i for i, (stable, _) in enumerate(rows) if stable]
    out = dict(blocks=kept, n=len(kept), assigned=len(rows), point=None)
    if kept:
        v = {f: mean(rows[i][1][f] for i in kept) for f in FORMATS}
        out.update(formats=v, point=score(rules(), v, rule)[0])
    return out


def report(a_rows, b_rows, blocks):
    """Charge each mixed parent once across both arms, even when a diagnostic fails."""
    grid = study()["grid"]
    single_depth = grid["single_depth"]
    if len(a_rows) != len(grid["depths"]) * len(grid["position"]) * blocks:
        raise ValueError("Incomplete mixed study")
    if any(r["depth"] != single_depth or r["pe"] != "rope" for r in b_rows):
        raise ValueError("Single-format branches require the four-layer RoPE parent")
    b = _groups(b_rows, blocks, FORMATS)
    register = rules()
    parents = {}
    by_depth = {}
    for depth in grid["depths"]:
        a = [r for r in a_rows if r["depth"] == depth]
        sensitivity = {}
        for pe, rule in (("rope", "RoPE"), ("nope", "NoPE")):
            mix = _groups([r for r in a if r["pe"] == pe], blocks, ("mix",))
            rows = [g["mix"] for g in mix]
            sensitivity[pe] = _subset([(r["stable_parent"], r["J"]) for r in rows], rule)
            shared = depth == single_depth and pe == "rope"
            for r in rows:
                pid = r["parent_id"]
                if pid in parents:
                    raise ValueError("Duplicate mixed parent")
                siblings = b[r["block"]].values() if shared else ()
                prefix = {k: r["warm_" + k] for k in ("examples", "tokens", "padding", "seconds")}
                if any(
                    s["parent_id"] != pid
                    or s["stable_parent"] != r["stable_parent"]
                    or any(s["warm_" + k] != v for k, v in prefix.items())
                    for s in siblings
                ):
                    raise ValueError("Inconsistent shared parent costs")
                low = min(g["gate_bind"] for g in r["by_format"].values())
                parents[pid] = dict(
                    **prefix,
                    branches=1 + len(siblings),
                    stable=r["stable_parent"],
                    gate_min=low,
                    below_90=low < 0.90,
                )
        by_depth[str(depth)] = dict(common_pass_A=sensitivity)

    budget = {}
    for metric in ("auc", "J"):
        v = {f: mean(g[f]["fixed_budget"][metric] for g in b) for f in FORMATS}
        point, margins = score(register, v, "RoPE")
        budget[metric] = dict(formats=v, point=point, margins=margins)
    stable_b = [
        (all(r["stable_parent"] for r in g.values()), {f: g[f]["auc"] for f in FORMATS}) for g in b
    ]
    by_depth[str(single_depth)].update(
        B=_audit(b), common_pass_B=_subset(stable_b, "RoPE"), budget_128k=budget
    )
    rows = a_rows + b_rows
    # Match both positional encodings and all four depths for the A sensitivity check.
    paired = [[r for r in a_rows if r["block"] == i] for i in range(blocks)]
    common_a = {}
    for pe, rule in (("rope", "RoPE"), ("nope", "NoPE")):
        matched = []
        for block in paired:
            v = {f: mean(r["J"][f] for r in block if r["pe"] == pe) for f in FORMATS}
            matched.append((all(r["stable_parent"] for r in block), v))
        common_a[pe] = _subset(matched, rule)
    physical, logical = {}, {}
    for k in ("examples", "tokens", "padding", "seconds"):
        joint = sum(r["joint_" + k] for r in rows)
        physical[k] = joint + sum(p[k] for p in parents.values())
        logical[k] = joint + sum(r["warm_" + k] for r in rows)
    return dict(
        tau=WARM,
        total_examples=(WARM + JOINT) * BATCH,
        parents=parents,
        by_depth=by_depth,
        common_pass_A=common_a,
        costs=dict(physical=physical, logical=logical),
    )


def markdown(result):
    def stable(group):
        return f"{group['n']}/{group['assigned']}"

    totals = result["costs"]
    return [
        "",
        "## Shared warm-up and learning time",
        "",
        f"Each path includes {WARM:,} mixed binding updates and {JOINT:,} joint updates. "
        f"Counting each of {len(result['parents'])} parents once gives "
        f"{totals['physical']['examples']:,} training examples. Repeating the prefix for every "
        f"path gives {totals['logical']['examples']:,} logical exposures.",
        "",
        "| RQ2a depth | Stable RoPE parents | Stable NoPE parents |",
        "|---:|---:|---:|",
        *[
            f"| {d} | {stable(row['common_pass_A']['rope'])} "
            f"| {stable(row['common_pass_A']['nope'])} |"
            for d, row in result["by_depth"].items()
        ],
        "",
        "RQ2b uses only four-layer RoPE parents. B2 counts questions through the second "
        "consecutive frame at or above 50% J "
        "(35% sensitivity). Censored runs keep the full budget. The 128k total-budget "
        "check uses the observed 104k joint frame. Stable-parent subsets are descriptive.",
        "",
        "| Depth | Stable RoPE parents | 50% censored | 35% censored | 104k AUC hits |",
        "|---:|---:|---:|---:|---:|",
        *[
            f"| {d} | {stable(v['common_pass_B'])} "
            f"| {sum(r['censor50'] for r in v['B'].values())} "
            f"| {sum(r['censor35'] for r in v['B'].values())} "
            f"| {v['budget_128k']['auc']['point']['hits']}/20 |"
            for d, v in result["by_depth"].items()
            if "B" in v
        ],
    ]
