"""Paired settings, native templates and output-token accounting."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ci_rasp.formats import FORMATS, render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((HERE / "study.json").read_text())
PROMPT = json.loads((ROOT / "configs/rq3_prompt.json").read_text())
SEED = STUDY["seed"]
OUTPUT_CAP = 32768
DEADLINES = (4096, 8192, 16384, OUTPUT_CAP)
GPU_COUNTS = (2, 3, 4)
CHECKPOINTS = {
    "gemma26": "google/gemma-4-26B-A4B-it",
    "granite8": "ibm-granite/granite-4.2-8b",
    "qwen36": "Qwen/Qwen3.6-35B-A3B",
    "granite30": "ibm-granite/granite-4.2-30b",
    "glm47": "zai-org/GLM-4.7-Flash",
    "gemma31": "google/gemma-4-31B-it",
    "qwen38": "Qwen/Qwen3.8-27B",
    "exaone45": "LGAI-EXAONE/EXAONE-4.5-33B",
}
EXTERNAL = ("gemma26", "granite8")
FULL = (*EXTERNAL, "qwen36")
DUAL = FULL


@dataclass(frozen=True)
class Setting:
    key: str
    on: bool

    @property
    def name(self):
        return self.key + ("-on" if self.on else "-off")

    @property
    def family(self):
        return self.key.rstrip("0123456789")

    @property
    def tp(self):
        return 1 if self.key == "granite8" else 2

    @property
    def shards(self):
        """Keep the rq3-32k request order, seeds and H4 pairing on every allocation."""
        return 4 // self.tp

    @property
    def template(self):
        opts = {"enable_thinking": self.on}
        if self.family == "granite":
            opts["low_effort"] = False
        return opts

    def params(self, seed, cap):
        # Qwen3.6 holds decoding fixed across modes to isolate the thinking switch.
        return dict(
            n=1,
            seed=int(seed),
            max_tokens=cap,
            temperature=0.7 if self.key == "qwen38" else 1.0,
            top_p=0.8 if self.key == "qwen38" else 0.95,
            top_k={"gemma": 64, "qwen": 20}.get(self.family, -1),
            min_p=0.0,
            presence_penalty=1.5 if self.family in ("qwen", "exaone") else 0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
            ignore_eos=False,
            detokenize=False,
        )

    def external_views(self):
        if self.key not in EXTERNAL:
            return ()
        return ("anonymous", "scientific") + (() if self.on else ("permuted", "prior"))

    def accepts(self, row):
        if row["panel"] == "ncbi":
            return row["view"] in self.external_views()
        return row["panel"] in self.counts(row["split"] == "calibration")

    def counts(self, calibration, *, trees=100):
        result = {"natural": (10 if calibration else 250) * 32}
        if calibration or not self.on:
            result["paired"] = (5 if calibration else 50) * 32
        if self.on and not calibration:
            result["extra"] = 950 * 8
        if self.external_views():
            result["ncbi"] = (4 if calibration else trees) * (64 if self.on else 100)
        return result


SETTINGS = {
    s.name: s
    for on in (False, True)
    for key in (DUAL if on else CHECKPOINTS)
    for s in [Setting(key, on)]
}


def plan():
    counts = {
        s.name: dict(
            test=sum(s.counts(False).values()),
            calibration=sum(s.counts(True).values()),
            tp=s.tp,
            logical_shards=s.shards,
            checkpoint=CHECKPOINTS[s.key],
            panels=s.counts(False),
            calibration_panels=s.counts(True),
            timing_pairs=38 if s.on else 0,
            external_views=s.external_views(),
            template=s.template,
        )
        for s in SETTINGS.values()
    }
    totals = {k: sum(x[k] for x in counts.values()) for k in ("test", "calibration")}
    totals["total"] = sum(totals.values())
    return dict(
        design="B1",
        gpu_layouts={
            str(n): dict(
                tp1_replicas=n,
                tp2_replicas=n // 2,
                smoke_replicas=sum(n // s.tp for s in SETTINGS.values()),
                smoke_short_inputs=len(FORMATS) * sum(n // s.tp for s in SETTINGS.values()),
            )
            for n in GPU_COUNTS
        },
        output_cap=OUTPUT_CAP,
        deadlines=list(DEADLINES),
        switches=STUDY["switches"],
        settings=counts,
        requests=totals,
        natural_base=123600,
        ncbi_target=100,
        ncbi_calibration=4,
        ncbi_prior=800,
        on=sum(x["test"] for k, x in counts.items() if k.endswith("-on")),
        hypotheses=["H1", "H2-N", "H4"],
    )


def prior_question(src, dst):
    return (
        f"Using your knowledge of NCBI Taxonomy, is [{dst}] a strict ancestor of [{src}]? "
        "Answer Yes or No."
    )


def messages(row):
    if row.get("view") == "prior":
        if row["fmt"] != "prior":
            raise ValueError("Prior baseline must be a single tree-free question")
        return [
            dict(
                role="system",
                content="Taxon names use n_ followed by the scientific name, "
                "with _ for a space and .HH for an escaped UTF-8 byte. Reply with exactly Yes or No.",
            ),
            dict(role="user", content=prior_question(row["src"], row["dst"])),
        ], ""
    if row.get("view") in ("scientific", "permuted", "anonymous"):
        from .ncbi import render as render_taxonomy

        body = render_taxonomy(row)
    else:
        body = render(SimpleNamespace(levels=row["levels"], names=row["names"]), row["fmt"])
    content = PROMPT["user"].format(body=body, src=row["src"], dst=row["dst"])
    return [
        dict(role="system", content=PROMPT["system"]),
        dict(role="user", content=content),
    ], body


G_START = "<|channel>thought\n"
G_END = "<channel|>"

# A conservative, English-language diagnostic for the final answer only.
# E.g. a malformed "Yes." is not in itself evidence of a refusal.
_ABSTENTION = re.compile(
    r"\b(?:i (?:do not|don't) know|(?:unable to|cannot|can't) "
    r"(?:reliably |confidently )?(?:determine|answer|verify|confirm|tell|say)|"
    r"(?:insufficient|not enough) (?:information|context)|"
    r"i(?: am|'m) (?:not sure|unsure)|i (?:refuse|decline) to answer)\b",
    re.IGNORECASE,
)


def check_mode(setting, rendered):
    """Catch templates that silently ignore enable_thinking."""
    if setting.family == "gemma":
        system = "<|turn>system\n"
        if (
            system not in rendered
            or rendered.split(system, 1)[1].startswith("<|think|>\n") != setting.on
        ):
            raise ValueError(f"Unexpected {setting.name} system thinking switch")
        suffix = "<|turn>model\n" + ("" if setting.on else G_START + G_END)
    else:
        suffix = "<think>" if setting.on else "</think>"
    if not rendered.rstrip().endswith(suffix.rstrip()):
        raise ValueError(f"Unexpected {setting.name} generation prefill")


def parse(setting, tokenizer, ids, finish, stop_ids):
    """Count generated tokens, including delimiters in O only. Never serialize reasoning."""
    ids = list(ids)
    tokens = ids[:-1] if ids and ids[-1] in stop_ids else ids

    def decode(part):
        return tokenizer.decode(
            part, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    text = decode(tokens)
    gemma = setting.family == "gemma"
    end = G_END if gemma else "</think>"
    markers = ("<think>", "</think>", "<|channel>", G_END)
    last = text
    t = start = None
    state = "off"
    if setting.on:
        # Granite and Qwen put the opener in the prompt. Gemma generates its own header.
        state = "missing"
        if not gemma or text.startswith(G_START):
            start = 0
            if gemma:
                start = next(
                    (
                        i
                        for i in range(1, min(len(tokens), 32) + 1)
                        if decode(tokens[:i]) == G_START
                    ),
                    None,
                )
            before, sep, last = text.partition(end)
            if not sep:
                last = ""
            inside = before[len(G_START) :] if gemma else before
            if sep and not inside.strip():
                # Tokenization may fuse the header with all following whitespace.
                # The closed channel is still semantically empty. O includes every id.
                t, state = 0, "empty"
            elif not any(m in inside for m in markers) and start is not None:
                if sep:
                    # Do not assign a token straddling the channel boundary by re-tokenizing.
                    e = tokenizer_ids_for_marker(tokenizer, end, tokens)
                    if e is not None and e >= start and decode(tokens[:e]) == before:
                        t = e - start
                        state = "counted" if t else "empty"
                elif finish in ("length", "repetition"):
                    t = len(tokens) - start
                    state = "truncated_open" if finish == "length" else "repetition_open"
    last = last.strip()
    label = last if finish == "stop" and last in PROMPT["labels"] else None
    if any(m in last for m in markers):
        t = None
        state = "unexpected"
    return dict(
        label=label,
        invalid=label is None,
        refusal=bool(
            finish == "stop"
            and state in ("off", "empty", "counted")
            and label is None
            and _ABSTENTION.search(last.replace("’", "'"))
        ),
        truncated=finish == "length",
        finish=finish,
        O=len(ids),
        T=t,
        thought_start=start if t else None,
        channel=state,
    )


def tokenizer_ids_for_marker(tokenizer, marker, tokens):
    """Find a generated closing marker even if it is not an atomic special token."""
    if hasattr(tokenizer, "encode"):
        needle = tokenizer.encode(marker, add_special_tokens=False)
        if needle:
            for i, t in enumerate(tokens):
                if t == needle[0] and tokens[i : i + len(needle)] == needle:
                    return i
    # Decoding a short tail also handles tokenizer-specific whitespace merges.
    for i in range(len(tokens) - 1, max(-1, len(tokens) - 64), -1):
        if tokenizer.decode(
            tokens[i:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).startswith(marker):
            return i
    return None


def cap_state(row):
    """Partition budget cuts using recorded channel boundaries, never generated text."""
    if row.get("missing"):
        return "missing"
    if not row.get("truncated"):
        return "stop"
    channel = row.get("channel")
    if channel == "off" or ("channel" not in row and row.get("setting", "").endswith("-off")):
        return "off"
    if row.get("T") is not None:
        if channel == "truncated_open":
            return "open"
        if channel in ("empty", "counted"):
            return "closed"
    return "unknown"


WARNING_CODES = frozenset(
    {
        "truncated",
        "high_p99_O",
        "low_tree_parse_rate",
        "low_format_parse_rate",
        "repetition",
        "refusal",
        "all_invalid",
        "all_ordinary_stops_invalid",
    }
)


def parse_stats(rows):
    """Describe scheduled and normally stopped answers separately, without an answer key."""

    def invalid(r):
        return bool(
            r.get("invalid")
            or r.get("truncated")
            or r.get("finish") == "repetition"
            or ("label" in r and r["label"] not in PROMPT["labels"])
        )

    def describe(group):
        n = len(group)
        observed = [r for r in group if not r["missing"]]
        bad = sum(map(invalid, observed))
        lengths = [r["O"] for r in observed if r.get("O") is not None]
        cuts = Counter(cap_state(r) for r in observed if r["truncated"])
        stops = [r for r in observed if r.get("finish") == "stop" and not r["truncated"]]
        bad_stops = sum(map(invalid, stops))
        refusals = sum(bool(r.get("refusal")) for r in stops)
        return dict(
            n=n,
            invalid=bad,
            all_invalid=bool(n and bad == n),
            missing=n - len(observed),
            missing_thought_count=sum(
                r.get("setting", "").endswith("-on") and r.get("T") is None for r in observed
            ),
            unexpected=sum(r.get("channel") == "unexpected" for r in observed),
            truncated=sum(cuts.values()),
            truncated_open=cuts["open"],
            truncated_closed=cuts["closed"],
            truncated_off=cuts["off"],
            truncated_unknown=cuts["unknown"],
            parse_rate=(len(observed) - bad) / n if n else 0.0,
            normal_stop=len(stops),
            normal_stop_invalid=bad_stops,
            normal_stop_parse_rate=(len(stops) - bad_stops) / len(stops) if stops else None,
            repetition=sum(r.get("finish") == "repetition" for r in observed),
            refusals=refusals,
            refusal_rate=refusals / n if n else 0.0,
            p99_O=float(np.quantile(lengths, 0.99)) if lengths else None,
        )

    groups = defaultdict(list)
    tree, prior = [], []
    for row in rows:
        fmt = row.get("fmt")
        if fmt == "prior":
            prior.append(row)
        else:
            tree.append(row)
            if fmt in FORMATS:
                groups[fmt].append(row)
    overall = describe(rows)
    trees = describe(tree)
    by_format = {key: describe(g) for key, g in groups.items()}
    baseline = describe(prior) if prior else None
    warnings = {
        "truncated": overall["truncated"],
        "high_p99_O": overall["p99_O"] is not None and overall["p99_O"] > 0.9 * OUTPUT_CAP,
        "low_tree_parse_rate": trees["n"] and trees["parse_rate"] < 0.95,
        "low_format_parse_rate": any(v["parse_rate"] < 0.90 for v in by_format.values()),
        "repetition": overall["repetition"],
        "refusal": overall["refusals"],
        "all_invalid": any(g["all_invalid"] for g in (*by_format.values(), trees, baseline) if g),
        "all_ordinary_stops_invalid": (
            trees["normal_stop"] > trees["refusals"]
            and trees["normal_stop_invalid"] == trees["normal_stop"]
        ),
    }
    return dict(
        **overall,
        tree=trees,
        by_format=by_format,
        prior=baseline,
        warnings=[code for code, present in warnings.items() if present],
    )


def _intact(setting, row):
    """Check the parser receipt, independent of model quality and the gold answer."""
    finish = row.get("finish")
    channel = row.get("channel")
    o, t = row.get("O"), row.get("T")
    if (
        row.get("missing") is not False
        or row.get("setting", setting.name) != setting.name
        or row.get("fmt") not in (*FORMATS, "prior")
        or (row["fmt"] == "prior" and "prior" not in setting.external_views())
        or type(o) is not int
        or not 0 <= o <= OUTPUT_CAP
        or (finish == "length" and o != OUTPUT_CAP)
        or finish not in ("stop", "length", "repetition")
        or row.get("truncated") is not (finish == "length")
        or "label" not in row
        or row["label"] not in (*PROMPT["labels"], None)
        or row.get("invalid") is not (row["label"] is None)
        or (finish != "stop" and row["label"] is not None)
    ):
        return False
    start = row.get("thought_start")
    if not setting.on:
        return channel == "off" and t is None and start is None
    if type(t) is not int or not 0 <= t <= o:
        return False
    if "thought_start" in row:
        if t and (type(start) is not int or not 0 <= start <= o - t):
            return False
        if not t and start is not None:
            return False
    return (
        (channel == "empty" and t == 0)
        or (channel == "counted" and t > 0)
        or (channel == "truncated_open" and finish == "length")
        or (channel == "repetition_open" and finish == "repetition")
    )


def prior_exception(setting, row):
    """A complete off-mode NCBI prior can stop with an invalid channel marker.

    Inspect the joined request and receipt. Keep the original invalid result,
    channel and cost, without recovering a label or consulting the gold answer.
    """
    i, o, u = row.get("I"), row.get("O"), row.get("U")
    return (
        not setting.on
        and "prior" in setting.external_views()
        and row.get("setting") == setting.name
        and row.get("split") == "calibration"
        and row.get("panel") == row.get("kind") == "ncbi"
        and row.get("view") == row.get("variant") == row.get("fmt") == "prior"
        and row.get("missing") is False
        and row.get("finish") == "stop"
        and row.get("truncated") is False
        and row.get("channel") == "unexpected"
        and row.get("invalid") is True
        and row.get("refusal") is False
        and all(k in row and row[k] is None for k in ("label", "T", "thought_start"))
        and type(i) is int
        and type(row.get("L")) is int
        and i == row["L"] > 0
        and type(o) is int
        and 0 < o <= OUTPUT_CAP
        and type(u) is int
        and u == i + o
    )


def decision(by_setting, cap, *, allow_prior_exception=True):
    """One fixed-cap calibration. Disable the prior amendment to replay rq3-32k-flex."""
    if cap != OUTPUT_CAP or not by_setting or not set(by_setting) <= SETTINGS.keys():
        return "REVIEW"
    keys = {SETTINGS[name].key for name in by_setting}
    if len(keys) != 1 or set(by_setting) != {s.name for s in SETTINGS.values() if s.key in keys}:
        return "REVIEW"
    for name, rows in by_setting.items():
        setting = SETTINGS[name]
        if not rows or not all(
            _intact(setting, row) or (allow_prior_exception and prior_exception(setting, row))
            for row in rows
        ):
            return "REVIEW"
        # A uniformly malformed panel of ordinary stops can signal a broken parser.
        # Do not infer this from sparse stops among cuts, refusals or repetitions.
        tree = parse_stats(rows)["tree"]
        if not tree["n"] or (
            tree["all_invalid"] and tree["normal_stop"] == tree["n"] and not tree["refusals"]
        ):
            return "REVIEW"
    return "PASS"
