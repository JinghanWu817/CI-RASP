"""Private working files. JSON for metadata and public, portable data schemas."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(path, value):
    atomic(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True) + "\n",
    )


def identity(path, expected):
    if path.exists():
        if read(path) != expected:
            raise ValueError(f"Conflicting run identity: {path}. Choose a new working directory.")
    else:
        write(path, expected)


@contextmanager
def exclusive(path):
    # Supported on the Linux GPU host and on macOS.
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_views(path):
    from .data import View

    views = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for key in ("levels", "names", "s", "t", "y"):
                row[key] = tuple(row[key])
            views.append(View(**row))
    if not views:
        raise ValueError("Empty data bank")
    return views


def save_views(path, views):
    if not views:
        raise ValueError("Refusing empty bank")
    atomic(path, "".join(canonical(asdict(v)) + "\n" for v in views))


def verify(folder, manifest):
    for name, digest in manifest.items():
        p = folder / name
        if not p.resolve().is_relative_to(folder.resolve()) or sha(p) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
