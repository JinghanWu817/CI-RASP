"""Study configuration, reproducible seeds and phase approvals."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "study.json"
FLAGS = {
    "confirmation": ("allow_training", "allow_data_generation"),
    "score": ("allow_test_access", "allow_data_generation"),
    "rq3": ("allow_test_access", "allow_data_generation", "allow_inference"),
}


def study():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    seeds = config["seeds"]
    if (
        config["blocks"] != {"P": 10, "A": 10, "B": 10}
        or config["formal_stages"] != ["P", "A", "B"]
        or config["grid"]
        != {
            "depths": [2, 3, 4, 6],
            "position": ["rope", "nope"],
            "single_depth": 4,
        }
        or config["warm_steps"] != 24000
        or config["mixed_steps"] != 128000
        or config["single_steps"] != 128000
        or config["binding_design"]["wd"] != 0.3
        or config["binding_design"]["mode"] != "shared-fixed"
        or seeds["formal"] != list(range(10))
    ):
        raise ValueError("Unexpected shared-prefix matrix")
    roots = list(seeds["formal"])
    roots += [
        seeds[k]
        for k in (
            "data_seed",
            "panel_seed",
            "probe_seed",
            "test_seed",
            "bootstrap_seed",
            "rq3_seed",
        )
    ]
    if any(type(s) is not int or not 0 <= s < 2**32 for s in roots):
        raise ValueError("Use nonnegative 32-bit integer seeds")
    if len(set(roots)) != len(roots):
        raise ValueError("Use distinct seeds across blocks and independent tasks")
    return config


def release_id():
    digest = hashlib.sha256()
    paths = [ROOT / "pyproject.toml", ROOT / "lab", ROOT / "scripts/slurm.sh"]
    paths += [ROOT / "docs" / name for name in ("PROTOCOL.md", "TRAINING.md", "DATA.md")]
    paths += list((ROOT / "tests").rglob("*.py"))
    paths += list((ROOT / "configs").rglob("*.json"))
    paths += [
        p for p in (ROOT / "src" / "ci_rasp").rglob("*") if p.suffix in (".py", ".csv", ".json")
    ]
    for p in sorted(paths):
        digest.update(p.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def require_approval(approval_path, stage):
    if stage not in FLAGS:
        raise PermissionError("Unknown phase")
    c = study()
    if any(c.get(flag) is not True for flag in FLAGS[stage]):
        raise PermissionError(f"{stage} disabled in reviewed study configuration")
    if c.get("frozen") is not True:
        raise PermissionError("Confirmation, scoring and LLM evaluation require a frozen release")
    if not approval_path:
        raise PermissionError("A separate phase approval is required")
    p = Path(approval_path).resolve()
    if p.is_relative_to(ROOT):
        raise PermissionError("Keep approval files outside the repository")
    rec = json.loads(p.read_text(encoding="utf-8"))
    if (
        rec.get("approved") is not True
        or rec.get("stage") != stage
        or rec.get("release") != release_id()
    ):
        raise PermissionError("Approval does not match this release and phase")
    if not isinstance(rec.get("run_id"), str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,71}", rec["run_id"]
    ):
        raise ValueError("Missing or invalid run identifier")
    if stage != "confirmation" and not re.fullmatch("[a-f0-9]{64}", str(rec.get("upstream", ""))):
        raise ValueError("Supply the approved upstream receipt digest")
    if stage == "confirmation" and (
        rec.get("wd") != c["binding_design"]["wd"] or rec.get("tau") != c["warm_steps"]
    ):
        raise ValueError("Confirmation requires the fixed mixed prefix")
    return rec


def child_seed(seed, *path):
    """Select a fixed SeedSequence child without advancing any RNG state."""
    seq = np.random.SeedSequence(seed, spawn_key=path)
    return int(seq.generate_state(1, dtype=np.uint64)[0])
