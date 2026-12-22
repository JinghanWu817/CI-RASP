"""The B1 plan must survive the complete adapter boundary without real model outputs."""

from collections import Counter
import json
import subprocess
import sys

import pytest

from ci_rasp.formats import FORMATS
from rq3 import ncbi, tokens
from rq3.controller import make_report
from rq3.models import SETTINGS, messages
from rq3.tests.test_ncbi import _archive
from rq3.tests.test_tokens import FakeTokenizer
from rq3.workflow import Audit, first_format, identity


def test_no_appendix_modules_on_production_import_path():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from rq3 import controller, workflow, panels, offline, analysis, external_stats
import sys
for module in ("structures","probes","token_sets","appendix_panels"):
    assert "rq3."+module not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("replicas", [2, 4])
def test_per_device_timing_crossover(replicas):
    for seed in (77201, 77202):
        schedule = [first_format(i, replicas, seed) for i in range(1, 39)]
        assert Counter(schedule) == {"A": 19, "H": 19}
        for rank in range(replicas):
            device = schedule[rank::replicas]
            assert all(a != b for a, b in zip(device, device[1:]))


@pytest.mark.parametrize("fmt", FORMATS)
def test_exact_slots_even_for_overlapping_scientific_names(fmt):
    tok = FakeTokenizer(byte=True)
    names = [ncbi.encode_name(n) for n in ("Alfa v00", "Alfa v00 X", "Alfa v00 X var. β", "v00")]
    r = dict(
        setting="granite8-off",
        panel="ncbi",
        fmt=fmt,
        levels=[1, 2, 3, 2],
        names=names,
        src=names[2],
        dst=names[1],
        view="scientific",
    )
    msg, body = messages(r)
    ids, info = tokens.encode(tok, msg, body, r, {})
    marks = tokens.unpack_marks(info)
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    for n in names:
        for k in ("open", "close") if fmt in ("N", "NH") else ("open",):
            mark = marks["nodes"][n][k]
            assert text[slice(*mark["chars"])] == n
            assert ids[slice(*mark["tokens"])] == mark["ids"]
    assert set(marks["nodes"]) == set(names)


def test_external_to_report(tmp_path, monkeypatch):
    path, *_ = _archive(tmp_path, monkeypatch)
    catalog, report = ncbi.build(path, 17, set())
    tree = next(t for t in catalog if t["split"] == "test")
    raw = list(ncbi.generate([tree], False))
    audit = Audit({"gemma26": FakeTokenizer(gemma=True), "granite8": FakeTokenizer()})
    rows = audit.block(raw, SETTINGS.values())
    assert len(rows) == 328
    assert Counter(r["view"] for r in rows) == {
        "anonymous": 128,
        "scientific": 128,
        "permuted": 64,
        "prior": 8,
    }
    for q in range(4):
        assert len({r["seed"] for r in rows if r["query"] == str(q)}) == 1
    for r in rows:
        if r["view"] == "prior":
            assert r["setting"].endswith("-off")
            msg, body = messages(r)
            assert not body and "Concept tree" not in str(msg)
            # The no-tree renderer has no access to non-endpoint metadata.
            assert messages({k: r[k] for k in ["fmt", "view", "src", "dst"]}) == (msg, body)
        uid, seed = identity(dict(r, src="renamed"), r["setting"])
        assert seed == r["seed"]
        r.update(
            I=r["L"],
            O=12,
            U=r["L"] + 12,
            label=r["answer"],
            correct=1,
            cap=4096,
            T=3 if r["setting"].endswith("-on") else None,
            missing=False,
            truncated=False,
            invalid=False,
        )
    make_report(tmp_path, rows, draws=8, appendix=False)
    out = json.loads((tmp_path / "results.json").read_text())
    assert out["ncbi"]["n"] == 1
    assert not out["settings"]
    assert "NCBI Taxonomy" in (tmp_path / "summary.md").read_text()
