"""Pinned digests of unordered tree codes. No RQ2 responses, prompts, or model files are read."""

import hashlib
import json
import re
from pathlib import Path

FILE = Path(__file__).with_name("exclusions.json")
SHA256 = "e9f69aa698c9ad002fe2e5505d5e15fa3fd0fe80d3057af01c4107fa12bf3a2e"
_COUNTS = {"rq2": 9780, "flash": 340}

# Each digest in status.json of the verified RQ2 return bundle binds complete.json.
# That receipt in turn binds the exact bytes of the corresponding shape registry.
_ARCHIVE = {
    "rq2-main": (
        "5880fca8bd08cf73a6f0f2122ac56810da06f7a4cd3d8340e3cf1182fc00e70a",
        "shapes.json",
        "b25522ddcbb4990200df74ec6f89d35bdf4e55698247e9dc8e9fde7f64fc1046",
    ),
    "rq2-score": (
        "c01bef5a3bf9558a7f7743441b4ef5520c94e374750eb453b6e2d593feefe8eb",
        "banks/shapes.json",
        "fa27d5f4fba2fac912a6362884716261438a5dbff0a2bc6f6d6731f688db15d4",
    ),
}


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _pinned(path, expected):
    try:
        data = path.read_bytes()
    except OSError:
        raise ValueError("Missing or unreadable RQ2/Flash exclusion evidence") from None
    if _digest(data) != expected:
        raise ValueError("RQ2/Flash exclusion evidence digest mismatch")
    return data


def verify():
    """Check the shipped corpus offline. Return only aggregate provenance."""
    if FILE.with_suffix(".sha256").read_text("ascii") != f"{SHA256}  exclusions.json\n":
        raise ValueError("Exclusion checksum manifest mismatch")
    catalog = json.loads(_pinned(FILE, SHA256))
    if set(catalog) != set(_COUNTS):
        raise ValueError("Expected two exclusion panels")
    for key, n in _COUNTS.items():
        rows = catalog[key]
        if (
            not isinstance(rows, list)
            or len(rows) != n
            or not all(isinstance(r, str) and re.fullmatch("[0-9a-f]{64}", r) for r in rows)
            or rows != sorted(set(rows))
        ):
            raise ValueError("Exclusion panel size, order or shape code mismatch")
    if not set(catalog["rq2"]).isdisjoint(catalog["flash"]):
        raise ValueError("Unexpected overlap between exclusion panels")
    return dict(
        **_COUNTS,
        unique=sum(_COUNTS.values()),
        sha256=SHA256,
        source="frozen_replay",
        archive_verified=False,
    )


def verify_archive(root: Path):
    """Compare replay with both historical bank digests if the lab retains receipts.

    The optional check binds the actual shapes used. It cannot authenticate the
    complete training source tree. A specified but incomplete archive is an error.
    """
    summary = verify()
    for run, (receipt, name, bank) in _ARCHIVE.items():
        directory = Path(root) / run
        meta = json.loads(_pinned(directory / "complete.json", receipt))
        if meta["files"].get(name) != bank:
            raise ValueError("Archived RQ2 shapes differ from replay")
        path = directory / name
        if path.exists() or path.is_symlink():
            raw = _pinned(path, bank)
            if run == "rq2-score":
                digests = sorted(_digest(x.encode("ascii")) for x in json.loads(raw))
                if digests != json.loads(FILE.read_bytes())["rq2"]:
                    raise ValueError("Archived RQ2 shape membership mismatch")
    return dict(summary, source="archive_match", archive_verified=True)
