"""Paired accuracy and token accounting. No dollar estimates from local inference."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import re
from statistics import mean
import numpy as np

from ci_rasp.scoring import rules as load_rules, score
from .prompts import NATIVE, check_items

rules = lru_cache(maxsize=1)(load_rules)


def distances(tokenizer_dir, setting):
    """Return a local-only offset mapper. Count exactly the prompt the server saw."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir.resolve(strict=True)), local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with offset mapping is required")
    template = tokenizer.get_chat_template()
    if hashlib.sha256(template.encode()).hexdigest() != setting["template_sha256"]:
        raise ValueError("Local chat template mismatch")

    def measure(row, usage):
        text = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
            **setting.get("extra_body", {}).get("chat_template_kwargs", {}),
        )
        spans = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        if len(spans) != usage["input"]:
            raise ValueError("Tokenizer disagrees with server input count")

        def position(name):
            start = re.search(r"\b" + re.escape(name) + r"\b", text).start()
            return next(i for i, (a, b) in enumerate(spans) if a <= start < b)

        return abs(position(row["metadata"]["src"]) - position(row["metadata"]["dst"]))

    return measure


def _complete(values):
    return mean(values) if None not in values else None


def _benefit(rows, measure, sign):
    y = {f: sign * rows[f][measure] for f in NATIVE}
    stats, _ = score(rules(), y, "common")
    result = {key: stats[key] for key in ("gap", "gain_vs_indent", "gain_vs_named_first")}
    for k in ["input", "distance"]:
        if any(row[k] is None for row in rows.values()):
            continue
        delta = []
        for pair in rules():
            a, b = pair["left"], pair["right"]
            chosen = pair["common"]
            rasp = y[chosen] if chosen != "-" else (y[a] + y[b]) / 2
            d = rows[a][k] - rows[b][k]
            base = y[a] if d < 0 else y[b] if d > 0 else (y[a] + y[b]) / 2
            delta.append(rasp - base)
        result["gain_vs_actual_" + k] = mean(delta)
    for a, b in [("H", "A"), ("NH", "N"), ("JI", "JC"), ("JI", "JF")]:
        result[a + "_vs_" + b] = y[a] - y[b]
    result["P4_interaction"] = result["H_vs_A"] - result["NH_vs_N"]
    return result


def _intervals(data, heights, seed, draws):
    """Resample complete trees within height, using identical draws across contrasts."""
    rng = np.random.Generator(np.random.PCG64(seed))
    x = np.array([[row[k] for k in data[0]] for row in data], dtype=float)
    sampled = np.zeros((draws, x.shape[1]))
    for h in sorted(set(heights)):
        ids = np.flatnonzero(np.asarray(heights) == h)
        for start in range(0, draws, 512):
            ix = rng.choice(ids, (min(512, draws - start), len(ids)), replace=True)
            sampled[start : start + len(ix)] += x[ix].sum(axis=1) / len(heights)
    low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
    return {
        k: dict(
            estimate=float(x[:, i].mean()),
            lo=float(low[i]),
            hi=float(high[i]),
            degenerate=bool(np.ptp(sampled[:, i]) < 1e-12),
        )
        for i, k in enumerate(data[0])
    }


def tree_diagnostics(rows, seed, draws):
    out = {}
    for metric, sign in [("J", 1), ("thinking", -1)]:
        if any(b[f][metric] is None for b in rows for f in NATIVE):
            out[metric] = None
            continue
        y = {f: mean(b[f][metric] for b in rows) for f in NATIVE}
        summary, margins = score(rules(), y, "common", lower_better=sign < 0)
        data = [_benefit(b, metric, sign) for b in rows]
        heights = [b["N"]["height"] for b in rows]
        intervals = _intervals(data, heights, seed, draws)
        hi = [v["H_vs_A"] for v, h in zip(data, heights) if h in (7, 8)]
        lo = [v["H_vs_A"] for v, h in zip(data, heights) if h in (4, 5)]
        out[metric] = dict(
            common=summary,
            margins=margins,
            tree_paired=intervals,
            H_vs_A_high_minus_low=(mean(hi) - mean(lo)) if hi and lo else None,
        )
    return out


def summarize(items, receipts, *, measure=None, seed=0, draws=20000):
    check_items(items)
    if {r["id"] for r in items} != set(receipts):
        raise ValueError("Expected one response per request")
    panels = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in items:
        usage = receipts[row["id"]]
        d = measure(row, usage) if measure and row["panel"] == "tree" else None
        panels[row["panel"]][row["block"]][row["fmt"]].append(
            dict(
                index=row["index"],
                correct=int(usage["parsed"] == row["answer"]),
                invalid=usage["parsed"] is None,
                answer=row["answer"],
                distance=d,
                seconds=usage["seconds"],
                allocated_seconds=usage["allocated_seconds"],
                cached=usage["cached"],
                finish=usage["finish"],
                cluster=row["metadata"].get("cluster"),
                input=usage["input"],
                output=usage["output"],
                thinking=usage["thinking"],
                height=row["metadata"].get("height"),
            )
        )
    output = {}
    for panel, blocks in panels.items():
        totals = defaultdict(list)
        for block, formats in blocks.items():
            for f, rows in formats.items():
                rows.sort(key=lambda r: r["index"])
                totals[f].extend(rows)
                ok = [r["correct"] for r in rows]
                vals = {
                    k: _complete([r[k] for r in rows])
                    for k in ("input", "output", "thinking", "distance")
                }
                formats[f] = dict(
                    J=int(all(ok)), accuracy=mean(ok), height=rows[0]["height"], **vals
                )
                if panel == "paired":
                    for i, key in enumerate(["source_both", "target_both", "tree_both"], 1):
                        formats[f][key] = int(ok[0] and ok[i])
        summary = {}
        for f, rows in totals.items():
            y = [r["correct"] for r in rows if r["answer"] == "Yes"]
            n = [r["correct"] for r in rows if r["answer"] == "No"]
            vals = {k: _complete([r[k] for r in rows]) for k in ("input", "output", "thinking")}
            vals["total_tokens"] = (
                vals["input"] + vals["output"]
                if vals["input"] is not None and vals["output"] is not None
                else None
            )
            vals.update(
                mean_latency=mean(r["seconds"] for r in rows),
                allocated_batch_seconds=sum(r["allocated_seconds"] for r in rows),
                cached=_complete([r["cached"] for r in rows]),
                finish=dict(Counter(r["finish"] for r in rows)),
            )
            if panel == "hibench":
                groups = defaultdict(list)
                for row in rows:
                    groups[row["cluster"]].append(row["correct"])
                vals.update(
                    graph_count=len(groups),
                    macro_graph_accuracy=mean(mean(g) for g in groups.values()),
                )
            if panel != "branching":
                vals["all_correct"] = mean(v[f]["J"] for v in blocks.values())
            if panel == "paired":
                for key in ("source_both", "target_both", "tree_both"):
                    vals[key] = mean(v[f][key] for v in blocks.values())
            summary[f] = dict(
                n=len(rows),
                accuracy=mean(r["correct"] for r in rows),
                invalid=sum(r["invalid"] for r in rows),
                balanced_accuracy=(mean(y) + mean(n)) / 2 if y and n else None,
                **vals,
            )
        result = dict(summary=summary, blocks=blocks)
        if panel == "paired":
            comparisons = []
            heights = []
            for b in blocks.values():
                heights.append(b["N"]["height"])
                comparisons.append(
                    {
                        f + "_" + k: b[f][k]
                        for f in NATIVE
                        for k in ("source_both", "target_both", "tree_both", "J")
                    }
                )
            result["paired_intervals"] = _intervals(comparisons, heights, seed, draws)
        if panel == "tree":
            result["comparisons"] = tree_diagnostics(list(blocks.values()), seed, draws)
            a, h = summary["A"], summary["H"]
            gain = h["all_correct"] - a["all_correct"]
            result["A_to_H"] = dict(
                J_change=gain,
                quality_screen=h["all_correct"] >= 0.95 and gain > -0.02 + 1e-12,
                lost_blocks=sum(v["A"]["J"] and not v["H"]["J"] for v in blocks.values()),
                total_token_ratio=(
                    h["total_tokens"] / a["total_tokens"]
                    if a["total_tokens"] and h["total_tokens"] is not None
                    else None
                ),
            )
        if panel in ("schema", "branching_xml"):
            j = {f: v["all_correct"] for f, v in summary.items()}
            result["xml_interaction"] = (j["H"] - j["A"]) - (j["NH"] - j["N"])
        output[panel] = result
    return output
