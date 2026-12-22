"""Block-level token matching and information restrictions, before inference."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, islice, product

import numpy as np

from ci_rasp.formats import FORMATS, XML

PRIMARY = "gemma26-on"
REPLICA = "granite8-on"
CELLS = tuple(product(("L", "R"), ("Yes", "No")))
FIELDS = ("L", "t0", "t1", "s0", "s1", "qs0", "qs1", "qt0", "qt1", "question", "generation")


def _group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def _signature(r):
    return (r["L"], *r["b_t"], *r["b_s"], *r["q_s"], *r["q_t"], r["i_question"], r["i_generation"])


def _matched(rows):
    return (
        bool(rows)
        and len({(_signature(r), r["endpoint_signature"], r["src"], r["dst"]) for r in rows}) == 1
    )


def _match(rows, only_53=False):
    """Require a complete four-cell crossing for every required contrast."""
    four = rows[0]["panel"] == "four"
    axis = "placement" if four else "d"
    levels = ("BL", "LB") if four else ((3, 5) if only_53 else (3, 4, 5))
    subset = [r for r in rows if r[axis] in levels]
    cells = _group(subset, "side", "answer")
    if (
        set(cells) != set(CELLS)
        or len({r["p"] for r in subset}) != 1
        or any(len(g) != len(levels) or {r[axis] for r in g} != set(levels) for g in cells.values())
    ):
        return dict(exact=False, near=False, deviation=None, signs={})
    exact = near = True
    signs = defaultdict(Counter)
    delta = 0
    for group in cells.values():
        exact &= _matched(group)
        near &= len({(r["endpoint_signature"], r["src"], r["dst"]) for r in group}) == 1
        for x, y in combinations(sorted(group, key=lambda r: r[axis]), 2):
            for key, a, b in zip(FIELDS, _signature(x), _signature(y), strict=True):
                signs[key]["+" if b > a else "-" if b < a else "0"] += 1
                delta = max(delta, abs(b - a))
    return dict(exact=exact, near=near and delta <= 1, deviation=delta, signs=dict(signs))


def choose(candidates, encode_row, width_ok=None):
    """Preserve original XML/eight/joint priorities, then isolate the endpoints.

    Stop at the first optimum. Width screening is only a speed hint after an
    exact joint match. A positive always requires actual full-template IDs.
    """
    selected = first = best = None
    attempted = rank = screened = 0
    for attempted, rows in enumerate(islice(candidates, 64), 1):
        if not rows or rows[0]["panel"] not in ("four", "six"):
            raise ValueError("Name matching is restricted to four/six panels")
        balanced = any(r["kind"] == "balance" for r in rows)
        groups = _group((r for r in rows if r["kind"] == "anchor"), "fmt")
        if best is not None and best[2] and balanced and width_ok and not width_ok(rows):
            screened += 1
            continue
        flips = []

        def passes(setting, formats):
            for fmt in FORMATS:
                if fmt not in formats:
                    continue
                items = groups.get((fmt,), [])
                records = [{**r, **encode_row(r, setting)} for r in items]
                if not items or not _match(records)["exact"]:
                    return False
                axis = "placement" if rows[0]["panel"] == "four" else "d"
                for g in _group(records, axis, "side").values():
                    flips.append(_same_inputs(g))
            return True

        xml = passes(PRIMARY, XML)
        eight = xml and passes(PRIMARY, set(FORMATS) - XML)
        joint_ok = eight and passes(REPLICA, FORMATS)
        six_ok = True
        if balanced and joint_ok:
            queries = [r for r in rows if r["fmt"] == "A" and r["kind"] in ("anchor", "balance")]
            six_ok = all(
                _six_questions([{**r, **encode_row(r, setting)} for r in group])
                for setting in (PRIMARY, REPLICA)
                for group in _group(queries, "variant").values()
            )
        score = (xml, eight, joint_ok, joint_ok and six_ok, joint_ok and all(flips))
        if first is None:
            first = score
        if best is None or score > best:
            best, selected, rank = score, rows, attempted
        if all(score):
            break
    if selected is None:
        raise ValueError("No legal name candidate")
    keys = ("xml", "eight", "joint")

    def diagnostics(score):
        return dict(six_questions=score[3] if balanced else None, flip=score[4])

    for r in selected:
        r["name_choice"] = dict(
            attempted=attempted,
            selected=rank,
            width_screened=screened,
            first=dict(zip(keys, first[:3])),
            chosen=dict(zip(keys, best[:3])),
            first_diagnostics=diagnostics(first),
            chosen_diagnostics=diagnostics(best),
        )
    return selected


def _strict(rows):
    anchors = [r for r in rows if r["kind"] == "anchor"]
    by_fmt = _group(anchors, "fmt")
    matches = {f: _match(g) for (f,), g in by_fmt.items()}
    exact = {f for f, v in matches.items() if v["exact"]}
    complete = set(FORMATS) == set(matches) and all(
        v["deviation"] is not None for v in matches.values()
    )
    strict_53 = (
        rows[0]["panel"] == "six"
        and set(FORMATS) == set(matches)
        and all(_match(g, True)["exact"] for g in by_fmt.values())
    )
    for r in rows:
        result = matches.get(r["fmt"], {})
        r.update(
            strict=set(FORMATS) == exact,
            strict_xml=XML <= exact,
            strict_json={"JI", "JF"} <= exact,
            strict_53=strict_53,
            strict_fmt=result.get("exact", False),
            deviation_fmt=result.get("deviation"),
            near=complete and all(v["near"] for v in matches.values()),
            max_deviation=max(v["deviation"] for v in matches.values()) if complete else None,
        )
    # Store per-format sign frequencies once per block.
    for (f,), group in by_fmt.items():
        group[0]["deviation_signs"] = matches[f]["signs"]


def joint(rows):
    """Intersect complete skeletons, never token counts across two tokenizers."""
    for group in _group((r for r in rows if "strict" in r), "panel", "block").values():
        passing = {r["setting"] for r in group if r["strict"]}
        for r in group:
            r["strict_joint"] = {PRIMARY, REPLICA} <= passing


def _diff(a, b):
    if len(a["_ids"]) != len(b["_ids"]):
        return None
    return [i for i, (x, y) in enumerate(zip(a["_ids"], b["_ids"])) if x != y]


def _separation(diffs):
    """Maximum width guaranteed not to intersect two changed-position sets."""
    if len(diffs) < 2 or not all(diffs):
        return None
    ordered = sorted((i, j) for j, indices in enumerate(diffs) for i in indices)
    return min(b - a for (a, x), (b, y) in zip(ordered, ordered[1:]) if x != y)


def _same_inputs(group, *, radii=False, projections=()):
    """Same question, coordinates, segmentation and all IDs free to the rule."""
    if not _matched(group):
        return False
    first = group[0]
    intervals = [(first["i_question"], first["L"])]
    if radii:
        for key in ("b_t", "b_s"):
            a, b = first[key]
            intervals.append((max(0, a - 6), min(first["L"], b + 6)))
    return all(
        all(r["_ids"][a:b] == first["_ids"][a:b] for a, b in intervals)
        and all(r["projections"][k] == first["projections"][k] for k in projections)
        for r in group
    )


def _windows(group, challenge):
    """No shifting or edit-distance realignment. A failed proof retains the rows."""
    diffs = []
    subsets = [group] if challenge else list(_group(group, "p").values())
    if len(group) != 4 or len(subsets) != (1 if challenge else 2):
        return False
    for subset in subsets:
        yes = [r for r in subset if r["answer"] == "Yes"]
        no = [r for r in subset if r["answer"] == "No"]
        if len(yes) != 1 or len(no) != (3 if challenge else 1):
            return False
        for negative in no:
            changes = _diff(yes[0], negative)
            negative["changed_positions"] = changes
            diffs.append(changes)
    separation = _separation(diffs)
    free = _same_inputs(group, radii=True, projections=("opposite",) if challenge else ())
    for r in group:
        r["window_separation"] = separation
        r["window_free_inputs_equal"] = free
        r["window_max"] = separation if free else None
    return free and separation is not None and separation >= 9


def _six_questions(group):
    if len(group) != 6:
        return False
    first = group[0]
    iq = first["i_question"]
    if any(r["i_question"] != iq or r["_ids"][:iq] != first["_ids"][:iq] for r in group):
        return False
    for slot, key in (("src", "q_s"), ("dst", "q_t")):
        for pair in _group(group, slot).values():
            if len(pair) != 2 or {r["answer"] for r in pair} != {"Yes", "No"}:
                return False
            a, b = pair[0][key]
            if pair[1][key] != [a, b] or pair[0]["_ids"][a:b] != pair[1]["_ids"][a:b]:
                return False
            # Mask only the ignored name. Even its position, width and the
            # remaining question/prefill could leak which target was chosen.
            hidden = "q_t" if key == "q_s" else "q_s"
            lo, hi = pair[0][hidden]
            if pair[1][hidden] != [lo, hi] or any(
                pair[0]["_ids"][sl] != pair[1]["_ids"][sl]
                for sl in (slice(None, lo), slice(hi, None))
            ):
                return False
    return True


def _diagnostics(rows):
    """All reported booleans require complete within-skeleton evidence."""
    panel, fmt = rows[0]["panel"], rows[0]["fmt"]
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    if panel == "challenge":
        groups = _group(rows, "d")
        valid = [_windows(g, True) for g in groups.values()]
        return dict(challenge=set(groups) == {(3,), (4,), (5,)} and all(valid))

    four = panel == "four"
    axis = "placement" if four else "d"
    count = 2 if four else 3
    anchors = kinds["anchor"]
    pairs = _group(anchors, axis, "side")
    flags = dict(
        flip=len(pairs) == 2 * count
        and all(
            len(g) == 2 and {r["answer"] for r in g} == {"Yes", "No"} and _same_inputs(g)
            for g in pairs.values()
        )
    )
    if kinds["BB"]:
        groups = _group(kinds["BB"] + [r for r in anchors if not r["inside"]], "side", "answer")
        flags["bb"] = len(groups) == 4 and all(len(g) == 2 and _matched(g) for g in groups.values())
    if kinds["swap_g"]:
        subset = kinds["swap_g"] + [r for r in anchors if r["d"] != 4]
        for key, axis_key in (("g", "g"), ("g_swap", "d")):
            groups = _group(subset, "side", "answer", axis_key)
            flags[key] = len(groups) == 8 and all(
                len(g) == 2 and _matched(g) for g in groups.values()
            )
    if fmt != "A" or not kinds["balance"]:
        return flags

    groups = _group(anchors + kinds["balance"], "variant")
    flags["six_questions"] = len(groups) == 2 * count and all(
        _six_questions(g) for g in groups.values()
    )

    def valid_pairs(kind, truth, allowed, radii=False):
        targets = kinds[kind]
        for target in targets:
            matches = [
                r for r in pairs.get((target[axis], target["side"]), []) if r["answer"] == truth
            ]
            if len(matches) != 1 or not _same_inputs(
                [target, *matches], radii=radii, projections=allowed
            ):
                return False
        return len(targets) == (2 * count if kind == "double" else count)

    flags["opposite"] = valid_pairs("double", "No", ("opposite",))
    if four:
        flags["fixed"] = valid_pairs("offset", "Yes", ("offset", "actual_offset"))
    else:
        flags["x"] = valid_pairs("x", "Yes", ("opposite", "marker", "p", "u", "v"), True)
        groups = _group(anchors + kinds["alt_p"], "side", "d")
        valid = [_windows(g, False) for g in groups.values()]
        flags["window"] = len(groups) == 6 and all(valid)
    return flags


def _paired(rows):
    flips = [r for r in rows if r["kind"] in ("anchor", "tree")]
    if (
        len(flips) != 2
        or len({(r["src"], r["dst"]) for r in flips}) != 1
        or ({r["answer"] for r in flips} != {"Yes", "No"})
    ):
        return
    changes = _diff(*flips)
    for r in flips:
        r["equal_length"] = changes is not None
        if changes:
            r["rho"] = r["L"] - 1 - max(changes)
            if r["window_width"]:
                layers = 5 if r["setting"].startswith("gemma") else 3
                r["within_local_cone"] = r["rho"] <= layers * (r["window_width"] - 1)


def annotate(rows):
    """Mutate a complete block or collection, retaining only compact audit records."""
    groups = _group(
        (r for r in rows if r["panel"] not in ("natural", "extra")), "panel", "setting", "block"
    )
    for (panel, _, _), group in groups.items():
        if panel in ("four", "six"):
            _strict(group)
        for items in _group(group, "fmt").values():
            if panel == "paired":
                _paired(items)
            else:
                flags = _diagnostics(items)
                for r in items:
                    r["eligible"] = flags
            for r in items:
                r.pop("_ids", None)
    joint(rows)
    return rows


def _support(rows, panel, diagnostic=False):
    counts = Counter(r["r"] for r in rows)
    p = {
        str(i): sorted({r.get("primary_p") or r.get("p", 0) for r in rows if r["r"] == i})
        for i in (1, 2, 3)
    }
    sides = sorted({r.get("chosen_side", r.get("side", "")) for r in rows})
    passes = len(rows) >= (30 if diagnostic else 60) and min(counts[i] for i in (1, 2, 3)) >= (
        8 if diagnostic else 15
    )
    if panel == "six":
        passes &= all(both == [1, 11] for both in p.values())
    if diagnostic:
        passes &= {"L", "R"} <= set(sides)
    return dict(n=len(rows), by_r=dict(counts), p=p, sides=sides, sufficient=passes)


# Only these five diagnostics have upper-bound tests. Units stay fixed on replay.
DIAGNOSTICS = ("six_questions", "opposite", "x", "window", "challenge")


def _stratum(items, panel, rule):
    row = items[0]
    if panel == "challenge":
        return row["r"], 0, row["side"]
    p = row.get("primary_p") or next((r["p"] for r in items if r["kind"] == "anchor"), row.get("p"))
    side = None
    if rule == "x":
        side = row.get("chosen_side") or next((r["side"] for r in items if r["kind"] == "x"), None)
    return row["r"], p, side


def _balance(bins, rule, ranks):
    challenge = rule == "challenge"
    cells = list(
        product(
            (1, 2, 3),
            (0,) if challenge else (1, 11),
            "LR" if rule in ("challenge", "x") else (None,),
        )
    )
    if set(bins) - set(cells):
        raise ValueError(f"Unexpected diagnostic stratum for {rule}")
    size = min(len(bins.get(cell, [])) for cell in cells)
    return [name for cell in cells for name in sorted(bins.get(cell, []), key=ranks.get)[:size]]


def roster(rows, seed):
    """Assign fixed, balanced block membership using only the input audit.

    Each eligible A block contributes at most one score per rule. A fixed rank
    is drawn over the original block universe, without inspecting any reply.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        row["balanced_rules"] = []
        if row["panel"] in ("six", "challenge") and row["fmt"] == "A":
            groups[row.get("setting", ""), row["panel"]][row["block"]].append(row)
    result = {}
    for (setting, panel), blocks in groups.items():
        ranks = {
            k: i for i, k in enumerate(np.random.default_rng(seed).permutation(sorted(blocks)))
        }
        for rule in DIAGNOSTICS:
            if (rule == "challenge") != (panel == "challenge"):
                continue
            strata = defaultdict(list)
            units = []
            for name, items in blocks.items():
                if panel == "six" and not items[0].get("selected"):
                    continue
                if not all(r.get("eligible", {}).get(rule) for r in items):
                    continue
                key = _stratum(items, panel, rule)
                strata[key].append(name)
                units.append(dict(items[0], primary_p=key[1], chosen_side=key[2]))
            members = _balance(strata, rule, ranks)
            for name in members:
                for row in blocks[name]:
                    row["balanced_rules"].append(rule)
            support = _support(units, panel, True)
            # Sides are already balanced inside each six-question/opposite/window block.
            sufficient = (
                len(members) >= 30 and min(support["by_r"].get(r, 0) for r in (1, 2, 3)) >= 8
            )
            result.setdefault(setting, {})[rule] = dict(
                support,
                balanced_n=len(members),
                sufficient=sufficient,
                members=members,
                eligible_cells={"/".join(map(str, c)): len(v) for c, v in sorted(strata.items())},
            )
    return result


def verify_roster(rows, seed):
    relevant = [r for r in rows if r["panel"] in ("six", "challenge") and r["fmt"] == "A"]
    inputs = [r.copy() for r in relevant]
    roster(inputs, seed)
    if any(
        a.get("balanced_rules") != b["balanced_rules"]
        for a, b in zip(relevant, inputs, strict=True)
    ):
        raise ValueError("Diagnostic membership changed after token auditing")


def _spread(values):
    if not values:
        return {}
    p50, p95 = np.percentile(values, [50, 95])
    return dict(n=len(values), maximum=max(values), p50=float(p50), p95=float(p95))


def coverage(rows):
    """Summarize strict intersections, directional discrepancies and proof coverage."""
    report = {}
    structural = (r for r in rows if r["panel"] in ("four", "six", "challenge"))
    for (setting, panel), group in _group(structural, "setting", "panel").items():
        blocks = _group(group, "block")
        units = [g[0] for g in blocks.values()]
        summary = dict(n=len(units), diagnostics={})
        report.setdefault(setting, {})[panel] = summary
        if panel != "challenge":
            assignments = [r["name_choice"] for r in units if r.get("name_choice")]
            if assignments:
                summary["naming"] = dict(
                    n=len(assignments),
                    changed=sum(t["selected"] != 1 for t in assignments),
                    coverage={
                        stage: {
                            tier: sum(t[stage][tier] for t in assignments)
                            for tier in ("xml", "eight", "joint")
                        }
                        for stage in ("first", "chosen")
                    },
                )
            for field in (
                "strict",
                "strict_xml",
                "strict_json",
                "strict_53",
                "strict_joint",
                "near",
            ):
                if panel == "four" and field == "strict_53":
                    continue
                summary[field] = _support([r for r in units if r[field]], panel)
            summary["deviation"] = _spread(
                [r["max_deviation"] for r in units if r["max_deviation"] is not None]
            )
            summary["formats"] = {}
            summary["exact_fraction"] = summary["strict"]["n"] / len(units)
            for (fmt,), subset in _group(group, "fmt").items():
                signs = defaultdict(Counter)
                for r in subset:
                    for key, s in r.get("deviation_signs", {}).items():
                        signs[key].update(s)
                unique = [g[0] for g in _group(subset, "block").values()]
                summary["formats"][fmt] = dict(
                    exact=sum(r["strict_fmt"] for r in unique),
                    signs=dict(signs),
                    deviation=_spread(
                        [r["deviation_fmt"] for r in unique if r["deviation_fmt"] is not None]
                    ),
                )
        probes = [
            r
            for r in group
            if "window_max" in r
            and r["answer"] == "Yes"
            and (panel == "challenge" or r["kind"] == "anchor")
        ]
        if probes:
            summary["windows"] = dict(
                comparisons=len(probes),
                free_input_mismatch=sum(not r["window_free_inputs_equal"] for r in probes),
                no_bound=sum(r["window_max"] is None for r in probes),
                max_width=_spread([r["window_max"] for r in probes if r["window_max"] is not None]),
            )
        for key in sorted({k for r in group for k in r["eligible"]}):
            candidates = [g for g in blocks.values() if any(key in r["eligible"] for r in g)]
            valid = [
                next((r for r in g if r["kind"] in ("x", "offset")), g[0])
                for g in candidates
                if all(r["eligible"][key] for r in g if key in r["eligible"])
            ]
            support = _support(valid, panel, True)
            if (panel == "six" and key in DIAGNOSTICS) or (
                panel == "challenge" and key == "challenge"
            ):
                bins = defaultdict(list)
                for r in valid:
                    bins[_stratum(blocks[(r["block"],)], panel, key)].append(r["block"])
                ranks = {k[0]: i for i, k in enumerate(blocks)}
                support["balanced_n"] = len(_balance(bins, key, ranks))
                support["sufficient"] &= support["balanced_n"] >= 30
            summary["diagnostics"][key] = dict(attempted=len(candidates), **support)
    return report
