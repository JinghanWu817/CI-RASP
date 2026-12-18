"""Digest-checked local checkpoint and progress storage for a single worker."""

import json
import os
import tempfile
from contextlib import contextmanager
from hashlib import sha256

import torch


@contextmanager
def _atomic(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            if os.path.exists(f.name):
                os.unlink(f.name)


def write_json(path, obj):
    with _atomic(path) as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def save(path, payload):
    with _atomic(path) as f:
        torch.save(payload, f)
    fingerprint = digest(path)
    write_json(path.with_suffix(".sha256.json"), dict(sha256=fingerprint))
    return fingerprint


def load(path, expected=None):
    fingerprint = json.loads(path.with_suffix(".sha256.json").read_text())["sha256"]
    if (expected and fingerprint != expected) or fingerprint != digest(path):
        raise ValueError(f"Checkpoint failed digest verification: {path.name}")
    return torch.load(path, weights_only=True, map_location="cpu")


class Resume:
    """Advance a commit pointer only once the new slot and sidecar are durable."""

    def __init__(self, root, identity):
        self.root = root
        self.path = root / "resume.json"
        self.identity = identity
        self.index = -1

    def restore(self):
        if not self.path.exists():
            return None
        entry = json.loads(self.path.read_text())
        self.index = entry["slot"]
        if self.index not in (0, 1) or entry["identity"] != self.identity:
            raise ValueError("Refuse cross-job resume")
        state = load(self.root / f"resume-{self.index}.pt", entry["sha256"])
        if (
            self.identity != state["identity"]
            or state["step"] != entry["step"]
            or state["stage"] != entry["stage"]
        ):
            raise ValueError("Resume identity or cursor mismatch")
        return state

    def commit(self, stage, step, **payload):
        self.index = (self.index + 1) % 2
        entry = dict(identity=self.identity, stage=stage, step=step)
        fingerprint = save(self.root / f"resume-{self.index}.pt", dict(entry, **payload))
        write_json(self.path, dict(entry, slot=self.index, sha256=fingerprint))
