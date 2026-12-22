"""Offline unit tests. No tokenizer, data bank or model files required."""

from __future__ import annotations

import re

import pytest

from ci_rasp.formats import FORMATS, NAMES
from ci_rasp.rq3.prompts import digest
from rq3 import tokens, token_sets, appendix_panels
from rq3.models import PROMPT, messages


class FakeTokenizer:
    """Fast-tokenizer protocol with a multibyte header and context-sensitive splits."""

    is_fast = True

    def __init__(self, *, byte=False, gemma=False, pattern=r"v\d+| +|[a-zA-Z]+|."):
        self.vocab = {}
        self.byte = byte
        self.gemma = gemma
        self.pattern = re.compile(pattern, re.DOTALL)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert add_generation_prompt
        text = "树 v01\n"
        if self.gemma:
            text += "<|turn>system\n"
            if kwargs.get("enable_thinking"):
                text += "<|think|>\n"
        text += "\n".join(m["content"] for m in messages)
        if self.gemma:
            text += "\n<|turn>model\n"
            if not kwargs.get("enable_thinking"):
                text += "<|channel>thought\n<channel|>"
        else:
            text += "\n<think>" if kwargs.get("enable_thinking") else "\n</think>"
        return self(text, add_special_tokens=False)["input_ids"] if tokenize else text

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False):
        assert not add_special_tokens
        pieces = list(self.pattern.finditer(text))
        ids = [99] + [self.vocab.setdefault(m[0], 100 + len(self.vocab)) for m in pieces]
        enc = {"input_ids": ids}
        if return_offsets_mapping:
            shift = 2 if self.byte else 0
            enc["offset_mapping"] = [(0, 0)] + [
                (m.start() + (shift if m.start() else 0), m.end() + shift) for m in pieces
            ]
        return enc


def _row(**kw):
    r = dict(
        panel="natural",
        setting="gemma26-off",
        levels=[1, 2, 3, 2],
        names=list(NAMES[:4]),
        src="v02",
        dst="v01",
        fmt="MD",
        block="test",
    )
    return dict(r, **kw)


def _encode(tokenizer, row, **kwargs):
    msg, body = messages(row)
    fn = appendix_panels.encode if row["panel"] in {"four", "six", "challenge"} else tokens.encode
    ids, fields = fn(tokenizer, msg, body, row, {}, **kwargs)
    return ids, dict(row, **fields)


@pytest.mark.parametrize("fmt", FORMATS)
def test_complete_template(fmt):
    row = _row(fmt=fmt)
    a, x = _encode(FakeTokenizer(), row)
    b, y = _encode(FakeTokenizer(byte=True), row)
    assert a == b and x == y and a[0] == 99
    marks = tokens.unpack_marks(x)
    assert x["b_t"] == marks["nodes"]["v01"]["open"]["tokens"]
    assert x["b_t"][0] > 1 and x["b_t"][1] < x["i_question"] < x["q_s"][0] < x["q_t"][0]
    assert x["distance"] == x["b_s"][0] - x["b_t"][0]
    assert x["ids_sha256"] == digest(a)
    if fmt in ("N", "NH"):
        assert x["close_to_source"] < 0
    assert tokens.verify_input(x, ids=a)
    assert tokens.verify_input(x, length=len(a), sha256=x["ids_sha256"])
    for kw in (dict(ids=a[::-1]), dict(length=len(a)), dict(length=len(a), sha256="bogus")):
        with pytest.raises(ValueError):
            tokens.verify_input(x, **kw)


def test_glue_and_mismatch():
    tokenizer = FakeTokenizer(pattern=r"<v|\d+>|.")
    _, x = _encode(tokenizer, _row(fmt="N"))
    assert tokens.unpack_marks(x)["nodes"]["v01"]["open"]["glue"] == [True, True]

    class Incorrect(FakeTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            result = super().apply_chat_template(*args, **kwargs)
            if kwargs["tokenize"]:
                result[-1] += 1
            return result

    with pytest.raises(ValueError, match="disagree"):
        _encode(Incorrect(), _row())
    with pytest.raises(ValueError, match="Incomplete name offsets"):
        _encode(FakeTokenizer(pattern=r"[^0]"), _row())


def test_visibility_and_paired():
    assert [tokens.visibility(span, 10, 4) for span in ([6, 8], [5, 7], [4, 6])] == [
        "full",
        "partial",
        "none",
    ]
    assert tokens.visibility([0, 1], 10, 4, visible=lambda u, i: i == 0) == "full"
    tokenizer = FakeTokenizer()
    rows = []
    for kind, levels, answer in (("anchor", [1, 2, 3, 2], "Yes"), ("tree", [1, 2, 2, 2], "No")):
        _, item = _encode(tokenizer, _row(panel="paired", kind=kind, levels=levels, answer=answer))
        rows.append(item)
    tokens.annotate(rows)
    assert rows[0]["rho"] == rows[1]["rho"] and rows[0]["rho"] > 0
    assert rows[1]["within_local_cone"] and "_ids" not in rows[0]


def test_dictionary_ambiguity_and_unknown(monkeypatch):
    # Exercise all depth+boundary types. A tiny synthetic alphabet keeps the
    # unit test independent of the cost of the 128-name production dictionary.
    monkeypatch.setattr(tokens, "NAMES", NAMES[:12])
    tokenizer = FakeTokenizer()
    table = tokens.calibrate(tokenizer, "MD", PROMPT, {})
    _, x = _encode(tokenizer, _row(), dictionary=table)
    assert x["k_src"] == x["k_dst"] == 4
    assert all(len(k) <= 8 for k in table.labels)
    assert ("v02", 3) in table.labels[(tokenizer.vocab["v02"],)]
    assert ("v02", 4) in table.labels[(tokenizer.vocab["v02"],)]
    _, x = _encode(tokenizer, _row(names=["v00", "v01", "v99", "v03"], src="v99"), dictionary=table)
    assert x["k_src"] is None
    with pytest.raises(ValueError, match="Foreign"):
        _encode(tokenizer, _row(fmt="H"), dictionary=table)


def _cases(panel):
    from rq3 import appendix_panels as panels, structures

    if panel == "four":
        trees = structures.four(2, ((4, 4, 4, 5), (2, 2, 2, 2)), "L")
    elif panel == "six":
        trees = structures.six(2, ((4, 5, 4, 4, 4), (4, 4, 4, 4, 4)), 11, "L")
    else:
        trees = structures.challenge(2, ((1,),) * 5, "L")
    common = dict(r=2, panel=panel, chosen_side="L", split="fixture", selected=True)
    cases = []
    for row, formats in panels._questions("fixture", trees, common):
        names = NAMES[: len(row["levels"])]
        for fmt in formats:
            cases.append(dict(row, fmt=fmt, names=names, src=names[row["s"]], dst=names[row["t"]]))
    return cases


@pytest.mark.parametrize("panel", ["four", "six", "challenge"])
def test_structural_eligibility(panel):
    from rq3.models import SETTINGS
    from rq3.appendix_panels import Audit

    audit = Audit({"gemma26": FakeTokenizer(gemma=True), "granite8": FakeTokenizer()})
    rows = audit.block(_cases(panel), [SETTINGS[k] for k in ("gemma26-on", "granite8-on")])
    assert all("_ids" not in r for r in rows)
    report = token_sets.coverage(rows)
    for setting in ("gemma26-on", "granite8-on"):
        assert report[setting][panel]["n"] == 1
    a = [r for r in rows if r["fmt"] == "A"]
    flags = a[0]["eligible"]
    assert all(flags.values()), flags
    if panel != "challenge":
        assert all(r["strict_joint"] for r in rows)
    if panel != "four":
        assert min(r["window_max"] for r in a if "window_max" in r) >= 9


def test_selection_and_near_match():
    rows = _cases("six")
    candidates = ([dict(r, trial=i) for r in rows] for i in range(4))

    def audit(r, setting):
        mismatch = (
            r["fmt"] == "JI"
            and r["d"] == 4
            and (r["trial"] == 0 or r["trial"] == 1 and setting == "granite8-on")
        )
        return dict(
            L=10 + int(mismatch),
            i_question=6,
            i_generation=10 + int(mismatch),
            b_t=[1, 2],
            b_s=[3, 4],
            q_s=[7, 8],
            q_t=[8, 9],
            endpoint_signature="fixed",
            _ids=[0] * 10,
        )

    choice = token_sets.choose(candidates, audit)[0]["name_choice"]
    assert choice["selected"] == choice["attempted"] == 3
    assert choice["first"] == dict(xml=True, eight=False, joint=False)
    assert all(choice["chosen"].values())

    items = [
        dict(r, **audit(dict(r, trial=0), "gemma26-on"), setting="gemma26-on")
        for r in rows
        if r["kind"] == "anchor"
    ]
    token_sets.annotate(items)
    assert all(r["strict_xml"] and r["strict_53"] and r["near"] for r in items)
    assert not any(r["strict"] or r["strict_joint"] or r["strict_json"] for r in items)


def test_window_proofs_fail_closed():
    tok = FakeTokenizer()
    rows = [_encode(tok, dict(r, setting="gemma26-on"))[1] for r in _cases("challenge")]
    # Add a shared difference to two negatives. No shifted-string repair is permitted.
    for r in rows:
        if r["site"] in (1, 2) and r["d"] == 4:
            r["_ids"][r["b_t"][1] + 11] = -1
    token_sets.annotate(rows)
    assert not any(r["eligible"]["challenge"] for r in rows)
    assert {r["window_max"] for r in rows if r["d"] == 4} == {0}
