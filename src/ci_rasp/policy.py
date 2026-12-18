"""Fail closed before allocating devices, minting data, or evaluating a model.

Study configuration travels with the source. External approval records are
deliberate operator safeguards, not cryptographic authorization or security ACLs.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "study.json"
FLAGS = {
    "development": ("allow_training", "allow_data_generation"),
    "confirmation": ("allow_training", "allow_data_generation"),
    "score": ("allow_test_access", "allow_data_generation"),
    "rq3": ("allow_test_access", "allow_data_generation", "allow_inference"),
}


def study():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def release_id():
    digest = hashlib.sha256()
    paths = [ROOT / "pyproject.toml", ROOT / "lab"]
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
    if stage != "development" and c.get("frozen") is not True:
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
    if not isinstance(rec.get("stream_key"), str) or not re.fullmatch(
        r"[0-9a-f]{32,64}", rec["stream_key"]
    ):
        raise ValueError("Provide an independent hexadecimal stream key")
    if stage != "development" and not re.fullmatch("[a-f0-9]{64}", str(rec.get("upstream", ""))):
        raise ValueError("Supply the approved upstream receipt digest")
    if stage == "confirmation" and (
        type(rec.get("ablation")) is not bool or rec.get("wd") not in c["grid"]["warm_wd"]
    ):
        raise ValueError("Record both the W choice and the advance ablation decision")
    return rec


def stream(key, label):
    return int.from_bytes(hashlib.sha256(f"{key}/{label}".encode()).digest()[:8], "big") & (
        (1 << 63) - 1
    )
