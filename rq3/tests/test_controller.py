import json
from collections import Counter

import pytest

from rq3.controller import calibrate_weight, make_report, phases, schedule
from rq3.models import SETTINGS
from rq3.panels import generate
from rq3.tests.test_tokens import FakeTokenizer
from rq3.workflow import Audit, manifest_rows


def test_one_fixed_cap_per_setting():
    groups = phases()
    assert [g[0] for g in groups] == ["off", "natural", "extra", "ncbi"]
    todo = Counter()
    for _, items in groups:
        for setting, panels in items.items():
            for panel in panels:
                todo[setting, panel] += 1
    assert todo == Counter({(s.name, k): 1 for s in SETTINGS.values() for k in s.counts(False)})
    calls = []

    def run(s, cap):
        calls.append((s, cap))
        return [
            dict(
                T=7 if SETTINGS[s].on else None,
                O=32000,
                truncated=False,
                missing=False,
                invalid=False,
                finish="stop",
                fmt="A",
                label="Yes",
                channel="counted" if SETTINGS[s].on else "off",
            )
        ]

    result = calibrate_weight("granite8", run)
    assert result["cap"] == 32768 and result["decision"] == "PASS"
    assert calls == [("granite8-off", 32768), ("granite8-on", 32768)]


def test_schedule_replays_same_order_for_timing():
    sample = [
        dict(
            id=f"{f}{i}",
            fmt=f,
            query=str(i % 4),
            block=f"extra-{i//4}",
            panel="extra",
            batch=1,
            first="H",
        )
        for f in ["A", "H"]
        for i in range(100)
    ]
    sample[100:] = sample[100:][::-1]
    rows = schedule(sample, {"extra"})
    assert [r["id"][1:] for r in rows if r["fmt"] == "H"] == [
        r["id"][1:] for r in rows if r["fmt"] == "A"
    ]
    with pytest.raises(ValueError):
        schedule(sample[:-1], {"extra"})


def test_miniature_chain(tmp_path):
    # One neutral mock tokenizer, one model pair, one small set of fixtures. No real weights.
    settings = [SETTINGS["gemma26-off"], SETTINGS["gemma26-on"], SETTINGS["granite8-on"]]
    auditor = Audit({"gemma26": FakeTokenizer(gemma=True), "granite8": FakeTokenizer()})
    samples = generate(91, False, set(), small=True)
    rows = list(manifest_rows(samples, auditor, settings))
    assert len({r["id"] for r in rows}) == len(rows)
    assert not any("_ids" in r for r in rows)
    assert {r["panel"] for r in rows} == {"natural", "paired", "extra"}
    for i, r in enumerate(rows):
        r.update(
            T=5 if r["setting"].endswith("-on") else None,
            I=r["L"],
            O=12,
            U=r["L"] + 12,
            label="Yes",
            correct=int(r["answer"] == "Yes"),
            missing=False,
            truncated=False,
            invalid=False,
        )
    make_report(tmp_path, rows, draws=20, appendix=False)
    doc = json.loads((tmp_path / "results.json").read_text())
    assert len(doc["settings"]) == 3
    assert "H3" not in (tmp_path / "summary.md").read_text()
