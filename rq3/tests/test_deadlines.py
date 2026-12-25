"""One set of completions, four retrospective deadlines. No generation or text."""

import json

import pytest

from rq3.budget import summarize
from rq3.models import DEADLINES, OUTPUT_CAP


def block(i=0, fmt="A", h=4, panel="natural"):
    return [
        dict(
            setting="gemma26-on",
            block=str(i),
            panel=panel,
            h=h,
            variant="x",
            fmt=fmt,
            query=str(q),
            correct=1,
            truncated=False,
            invalid=False,
            missing=False,
            O=o,
            T=o - 3,
            I=100,
            thought_start=2,
            channel="counted",
            finish="stop",
        )
        for q, o in enumerate([14, 4096, 4097, OUTPUT_CAP])
    ]


def table(rows):
    return summarize(rows, seed=88, draws=50)["settings"]["gemma26-on"]


def test_exact_stop_does_not_count_as_length_and_prefix_is_not_a_rerun():
    assert DEADLINES == (4096, 8192, 16384, 32768)
    data = table(block())["natural"]["A"]
    early = data["curve"][4096]
    assert early["accuracy"] == early["valid"] == 0.5 and early["J"] == 0
    assert early["pending"] == 0.5 and early["tree_pending"] == 1
    assert early["O"] == (14 + 3 * 4096) / 4 and early["U"] == 100 + early["O"]
    assert early["T"] == (11 + 4093 + 4094 * 2) / 4
    end = data["curve"][32768]
    assert end["J"] == 1 and end["pending"] == 0
    assert data["truncated"] == 0


def test_length_counts_as_paid_failure_even_with_answer_in_prefix():
    rows = block()
    rows[-1].update(finish="length", truncated=True, channel="truncated_open", T=32766)
    data = table(rows)["natural"]["A"]
    end = data["curve"][32768]
    assert end["J"] == 0 and end["accuracy"] == end["valid"] == 0.75
    assert end["pending"] == 0.25 and end["tree_pending"] == 1
    assert end["O"] == (14 + 4096 + 4097 + 32768) / 4
    assert data["truncated_open"] == 1
    assert data["by_height"][4]["trees_with_cut"] == 1


def test_technical_missing_stays_unknown_but_known_error_determines_J():
    rows = block()
    rows[-1].update(missing=True, O=None, T=None, finish="technical", correct=None)
    data = table(rows)["natural"]["A"]
    end = data["curve"][32768]
    assert end["J"] is None and end["accuracy"] is None and end["pending"] is None
    assert end["bounds"]["accuracy"] == [0.75, 1]
    assert end["bounds"]["U"][1] - end["bounds"]["U"][0] == 32768 / 4
    assert data["curve"][4096]["J"] == 0
    rows[0].update(correct=0)
    assert table(rows)["natural"]["A"]["curve"][32768]["J"] == 0


def test_h4_pool_once_and_no_ncbi_view_leakage():
    rows = block() + block(1, panel="extra") + block(0, "H") + block(1, "H", panel="extra")
    rows += [dict(r, panel="ncbi", view=v) for v in ("anonymous", "scientific") for r in block()]
    rows[3].update(truncated=True, finish="length")
    d = table(rows)
    assert d["H4"]["A"]["trees"] == 2 and d["natural"]["A"]["trees"] == 1
    assert d["ncbi/anonymous"]["A"]["trees"] == d["ncbi/scientific"]["A"]["trees"] == 1
    assert d["H4"]["A"]["curve"][32768]["J"] == 0.5
    assert d["H4"]["A"]["ci95"]["J"] == [0, 1]
    assert d == table(rows[::-1])
    json.dumps(d, allow_nan=False)


def test_corrupt_or_incomplete_receipts_cannot_define_a_curve():
    with pytest.raises(ValueError):
        table(block()[:-1])
    extra = block()
    extra[0]["O"] = 32769
    with pytest.raises(ValueError):
        table(extra)
