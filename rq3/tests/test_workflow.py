import subprocess

import pytest

from ci_rasp.policy import release_id
from rq3.models import ROOT, STUDY
from rq3.workflow import (
    authorize,
    device_family,
    fingerprint,
    identity,
    sealed,
    validate_sources,
    verify,
    write_rows,
)


def test_frozen_reference_and_closed_controls(tmp_path, monkeypatch):
    assert release_id() == STUDY["rq2"] == (ROOT / "scripts/rq2.sha256").read_text().strip()
    assert len(fingerprint()) == 64
    assert fingerprint() == (ROOT / "rq3/rq3.sha256").read_text().strip()
    monkeypatch.setitem(STUDY["switches"], "frozen", False)
    for op in ("prepare", "calibrate", "evaluate", "report"):
        with pytest.raises(PermissionError):
            authorize(op, tmp_path / "work", tmp_path / "absent")
    assert not list(tmp_path.iterdir())


def test_cli_phases_require_external_approval(tmp_path):
    for cmd in ["prepare", "calibrate", "evaluate", "report"]:
        p = subprocess.run(
            [str(ROOT / "lab-rq3"), cmd, "--workdir", str(tmp_path / "work")],
            capture_output=True,
            text=True,
        )
        assert p.returncode == 2 and "Supply private external paths" in p.stderr
    assert not list(tmp_path.iterdir())


def test_item_identity():
    a = dict(
        panel="paired",
        s=2,
        t=1,
        split="test",
        block="b1",
        query="left",
        kind="anchor",
        variant="3-L",
        src="v22",
        dst="v10",
        fmt="N",
    )
    b = dict(a, variant="5-R", fmt="H")
    id1, seed1 = identity(a, "gemma26-on")
    id2, seed2 = identity(b, "gemma26-on")
    assert id1 != id2 and seed1 == seed2
    assert identity(a, "gemma26-off")[1] == seed1
    assert identity(dict(a, split="calibration"), "gemma26-off")[1] != seed1


def test_exclusions():
    d = {"rq2": ["a" * 20], "flash": ["b" * 20]}
    assert validate_sources(d) == {"a" * 20, "b" * 20}
    for bad in (dict(d, flash=[]), {}, dict(d, flash=["garbage"])):
        with pytest.raises(ValueError):
            validate_sources(bad)


def test_summary_counts_each_query_once():
    from rq3.models import SETTINGS
    from rq3.panels import generate
    from rq3.tests.test_tokens import FakeTokenizer
    from rq3.workflow import Audit, design_audit

    examples = generate(31, False, set(), small=True)
    audit = Audit({"gemma26": FakeTokenizer(gemma=True)})
    views = audit.block(
        [next(examples) for _ in range(32)], [SETTINGS["gemma26-on"], SETTINGS["gemma26-off"]]
    )
    result = design_audit(views)
    assert result["panels"]["natural"]["truth"] == {"Yes": 2, "No": 2}
    assert result["panels"]["natural"]["questions"] == 4
    assert len(result["tokens"]) == 16
    views[-1]["answer"] = "No" if views[-1]["answer"] == "Yes" else "Yes"
    with pytest.raises(ValueError):
        design_audit(views)


def test_locked_work(tmp_path):
    p = tmp_path / "manifest.jsonl"
    write_rows(p, [dict(k=2)])
    with pytest.raises(FileExistsError):
        write_rows(p, [dict(k=3)])
    meta = sealed(tmp_path, ["manifest.jsonl"], "settings")
    assert verify(tmp_path, meta, "settings") is None
    with pytest.raises(ValueError):
        verify(tmp_path, meta, "other")
    p.write_text("changed")
    with pytest.raises(ValueError):
        verify(tmp_path, meta, "settings")


def test_mask_config():
    from rq3.workflow import verify_architecture

    verify_architecture(
        "gemma26",
        {
            "text_config": {
                "num_hidden_layers": 30,
                "sliding_window": 1024,
                "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
            }
        },
    )
    with pytest.raises(ValueError):
        verify_architecture("gemma26", {"num_hidden_layers": 30, "sliding_window": 2048})
    with pytest.raises(ValueError):
        verify_architecture("qwen36", {"num_hidden_layers": 40, "linear_conv_kernel_dim": 8})


def test_device_groups():
    assert device_family([("NVIDIA RTX A6000", 49140)] * 4) == "A6000"
    assert device_family([("NVIDIA RTX 6000 Ada Generation", 49140)] * 4) == "Ada"
    with pytest.raises(ValueError):
        device_family(
            [("NVIDIA RTX A6000", 49140)] * 3 + [("NVIDIA RTX 6000 Ada Generation", 49140)]
        )
    with pytest.raises(ValueError):
        device_family([("NVIDIA RTX A6000", 24000)] * 4)
