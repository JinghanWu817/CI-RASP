import pytest

from rq3.models import (
    DEADLINES,
    OUTPUT_CAP,
    SETTINGS,
    WARNING_CODES,
    cap_state,
    check_mode,
    decision,
    messages,
    parse,
    parse_stats,
    plan,
)


def test_budget_and_modes():
    p = plan()
    assert p["output_cap"] == OUTPUT_CAP == 32768
    assert tuple(p["deadlines"]) == DEADLINES == (4096, 8192, 16384, 32768)
    assert all(s.params(4, OUTPUT_CAP)["max_tokens"] == OUTPUT_CAP for s in SETTINGS.values())
    assert p["requests"] == {"test": 156400, "calibration": 6592, "total": 162992}
    assert len(p["settings"]) == 11
    assert p["settings"]["gemma26-on"]["test"] == 22000
    assert p["settings"]["granite8-on"]["calibration"] == 736
    assert p["settings"]["qwen36-on"]["test"] == 15600
    assert SETTINGS["granite8-off"].template == {"enable_thinking": False, "low_effort": False}
    assert SETTINGS["qwen38-off"].params(4, OUTPUT_CAP)["temperature"] == 0.7
    assert SETTINGS["exaone45-off"].params(4, OUTPUT_CAP)["presence_penalty"] == 1.5
    assert p["switches"] == dict(
        frozen=True, allow_data_generation=True, allow_test_access=True, allow_inference=True
    )


def test_query_blind():
    a = dict(fmt="MD", names=["v01", "v23", "v02"], levels=[1, 2, 2], src="v23", dst="v01")
    m1, b = messages(a)
    m2, c = messages(dict(a, dst="v02"))
    assert c == b and b.endswith("\n")
    assert (
        m1[1]["content"].split("\n\nQuestion")[0]
        == m2[1]["content"].split("\n\nQuestion")[0]
        == "Concept tree\n" + b[:-1]
    )


def test_prefills():
    for s in SETTINGS.values():
        suffix = "<think>\n" if s.on else "</think>\n\n"
        if s.family == "gemma":
            suffix = (
                "<|turn>system\n"
                + ("<|think|>\n" if s.on else "")
                + "<turn|>\n<|turn>model\n"
                + ("" if s.on else "<|channel>thought\n<channel|>")
            )
        check_mode(s, suffix)
    with pytest.raises(ValueError):
        check_mode(SETTINGS["granite8-off"], "<think>\n")
    with pytest.raises(ValueError):
        check_mode(SETTINGS["gemma26-on"], "<|turn>model\n<|channel>thought\n<channel|>")


class Toy:
    eos_token_id = 0

    def decode(self, ids, **kwargs):
        return "".join(
            [
                "<eos>",
                "Yes",
                "No",
                "<|channel>",
                "thought",
                "\n",
                "<channel|>",
                "private",
                "</think>",
                "<think>",
                "Not Yes",
                "thought\nprivate",
                "I cannot determine.",
            ][i]
            for i in ids
        )


@pytest.mark.parametrize(
    "setting,tokens,finish,answer,cost",
    [
        ("gemma26-on", [3, 4, 5, 7, 6, 1, 0], "stop", "Yes", 1),
        ("gemma26-on", [3, 4, 5, 6, 1, 0], "stop", "Yes", 0),
        ("gemma26-on", [3, 11, 6, 1, 0], "stop", "Yes", None),
        ("granite8-on", [7, 8, 5, 2, 0], "stop", "No", 1),
        ("qwen36-on", [8, 1, 0], "stop", "Yes", 0),
        ("qwen36-on", [7, 7], "length", None, 2),
        ("qwen36-on", [7, 7], "repetition", None, 2),
        ("gemma26-on", [3, 4, 5, 7, 7], "repetition", None, 2),
        ("gemma26-on", [3, 4, 5, 7, 6, 1], "length", None, 1),
        ("granite8-on", [1, 0], "stop", None, None),
        ("gemma26-on", [3, 4, 5, 7, 7], "length", None, 2),
        ("gemma26-off", [3, 4, 5, 7, 6, 1], "stop", None, None),
        ("glm47-off", [1, 0], "length", None, None),
        ("qwen38-off", [10, 0], "stop", None, None),
        ("exaone45-off", [2, 5, 0], "stop", "No", None),
    ],
)
def test_actual_generated_channel(setting, tokens, finish, answer, cost):
    r = parse(SETTINGS[setting], Toy(), tokens, finish, {0})
    assert r["label"] == answer and r["T"] == cost
    assert r["O"] == len(tokens) and r["invalid"] == (answer is None)
    start = 3 if setting.startswith("gemma") else 0
    assert r["thought_start"] == (start if cost else None)
    assert "private" not in repr(r)


def _row(name, tokens, finish="stop", fmt="A"):
    return dict(
        parse(SETTINGS[name], Toy(), tokens, finish, {0}),
        setting=name,
        fmt=fmt,
        missing=False,
    )


def _paired(on):
    return {"qwen36-on": on, "qwen36-off": [_row("qwen36-off", [2, 0])]}


def test_cap_is_fixed_and_modes_must_match():
    good = _row("qwen36-on", [7, 8, 1, 0])
    paired = _paired([good])
    assert decision(paired, OUTPUT_CAP) == "PASS"
    for cap in DEADLINES[:-1]:
        assert decision(paired, cap) == "REVIEW"
    assert decision({"qwen36-on": [good]}, OUTPUT_CAP) == "REVIEW"
    assert decision({"unknown": [good]}, OUTPUT_CAP) == "REVIEW"
    assert decision(_paired([]), OUTPUT_CAP) == "REVIEW"


@pytest.mark.parametrize(
    "changes",
    [
        dict(missing=True),
        dict(setting="gemma26-on"),
        dict(fmt="UNKNOWN"),
        dict(fmt="prior"),
        dict(O=OUTPUT_CAP + 1),
        dict(O=None),
        dict(T=None),
        dict(T=-1),
        dict(T=5),
        dict(thought_start=None),
        dict(thought_start=4),
        dict(channel="missing"),
        dict(channel="unexpected"),
        dict(channel="truncated_open"),
        dict(channel="off"),
        dict(finish="abort"),
        dict(truncated=True),
        dict(label=None),
        dict(label="raw text", invalid=True),
    ],
)
def test_inconsistent_receipts_are_technical_failures(changes):
    row = dict(_row("qwen36-on", [7, 8, 1, 0]), **changes)
    assert decision(_paired([row]), OUTPUT_CAP) == "REVIEW"


def test_one_budget_generates_multiple_warnings_without_resampling():
    cut = _row("qwen36-on", [7] * OUTPUT_CAP, "length")
    assert cut["channel"] == "truncated_open" and cut["T"] == cut["O"] == OUTPUT_CAP
    assert cut["invalid"] and cut["label"] is None and cap_state(cut) == "open"
    malformed = _row("qwen36-on", [7, 8, 10, 0])
    rows = [cut] * 99 + [malformed]
    assert decision(_paired(rows), OUTPUT_CAP) == "PASS"
    stats = parse_stats(rows)
    assert stats["p99_O"] == OUTPUT_CAP
    assert stats["tree"]["all_invalid"]
    assert stats["normal_stop"] == stats["normal_stop_invalid"] == 1
    assert stats["normal_stop_parse_rate"] == 0
    assert (
        {
            "truncated",
            "high_p99_O",
            "low_tree_parse_rate",
            "low_format_parse_rate",
            "all_invalid",
            "all_ordinary_stops_invalid",
        }
        == set(stats["warnings"])
        <= WARNING_CODES
    )
    assert decision(_paired([cut]), OUTPUT_CAP) == "PASS"
    assert parse_stats([cut])["normal_stop_parse_rate"] is None
    high = dict(_row("qwen36-on", [8, 1, 0]), O=OUTPUT_CAP - 1)
    assert decision(_paired([high]), OUTPUT_CAP) == "PASS"
    assert parse_stats([high])["warnings"] == ["high_p99_O"]


def test_budget_cuts_partition_by_format_and_keep_unknown_distinct():
    rows = [
        _row("gemma26-on", [3, 4, 5, 7], "length"),
        _row("gemma26-on", [3, 4, 5, 7, 6, 1], "length"),
        _row("gemma26-on", [3, 11, 6], "length"),
        _row("gemma26-on", [3, 4, 5, 6, 2], "stop"),
        _row("gemma26-on", [3, 4, 5, 6], "length", fmt="H"),
    ]
    assert [cap_state(r) for r in rows] == ["open", "closed", "unknown", "stop", "closed"]
    stats = parse_stats(rows)
    a = stats["by_format"]["A"]
    assert a["truncated"] == 3 and a["invalid"] == 3
    assert a["truncated_open"] == a["truncated_closed"] == a["truncated_unknown"] == 1
    assert a["normal_stop_parse_rate"] == 1 and a["parse_rate"] == 0.25
    assert stats["by_format"]["H"]["truncated_closed"] == 1
    off = _row("gemma26-off", [1], "length")
    assert parse_stats([off])["truncated_off"] == 1
    pair = {"gemma26-on": rows, "gemma26-off": [off]}
    assert decision(pair, OUTPUT_CAP) == "REVIEW"  # Ambiguous token spanning a boundary.
    del rows[2]
    assert decision(pair, OUTPUT_CAP) == "REVIEW"  # Premature length stop.
    for row in [*rows, off]:
        if row["truncated"]:
            row["O"] = OUTPUT_CAP
    assert decision(pair, OUTPUT_CAP) == "PASS"
    assert cap_state(dict(off, missing=True)) == "missing"
    assert "private" not in repr(stats)


def test_malformed_format_alone_is_diagnostic_and_missing_is_separate():
    malformed = _row("qwen36-on", [7, 8, 10, 0])
    valid = _row("qwen36-on", [8, 1, 0], fmt="H")
    assert decision(_paired([valid, malformed]), OUTPUT_CAP) == "PASS"
    missing = dict(valid, missing=True, O=None, label=None, finish="technical")
    stats = parse_stats([valid, malformed, missing])
    assert stats["missing"] == stats["invalid"] == 1
    assert stats["by_format"]["A"]["all_invalid"] and not stats["tree"]["all_invalid"]
    assert stats["parse_rate"] == 1 / 3 and stats["normal_stop_parse_rate"] == 0.5
    assert "all_invalid" in stats["warnings"]


def test_repetition_and_refusals_are_invalid_outcomes_not_channel_failures():
    repeated = _row("qwen36-on", [7, 7], "repetition")
    assert repeated["channel"] == "repetition_open"
    assert not repeated["truncated"] and repeated["T"] == 2
    refusal = _row("qwen36-on", [7, 8, 12, 0])
    private = _row("qwen36-on", [12, 8, 10, 0])
    assert refusal["refusal"] and not private["refusal"]
    assert decision(_paired([repeated]), OUTPUT_CAP) == "PASS"
    assert decision(_paired([refusal]), OUTPUT_CAP) == "PASS"
    stats = parse_stats([repeated, refusal])
    assert stats["invalid"] == 2 and stats["truncated"] == 0
    assert stats["normal_stop"] == stats["refusals"] == stats["repetition"] == 1
    assert {"repetition", "refusal"} <= set(stats["warnings"])
    assert "cannot determine" not in repr((refusal, stats))
