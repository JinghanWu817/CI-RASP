import hashlib
import json

import pytest

from rq3 import exclusions as ex
from rq3.tree_core import excluded_shape


def test_published_catalog_is_canonical_and_contains_only_shapes():
    result = ex.verify()
    assert result == {
        "rq2": 9780,
        "flash": 340,
        "unique": 10120,
        "sha256": ex.SHA256,
        "source": "frozen_replay",
        "archive_verified": False,
    }
    catalog = json.loads(ex.FILE.read_bytes())
    from rq3.workflow import validate_sources

    seen = validate_sources(catalog)
    assert len(seen) == 10120
    assert all(len(k) == 64 for k in seen)
    key = "a" * 20
    seen.add(hashlib.sha256(key.encode("ascii")).hexdigest())
    assert excluded_shape(key, seen)
    assert not excluded_shape("b" * 20, seen)
    assert excluded_shape(key, {key})


def test_replaced_catalog_cannot_supply_its_own_checksum(monkeypatch, tmp_path):
    path = tmp_path / "exclusions.json"
    path.write_text('{"rq2": [], "flash": []}')
    sha = path.with_suffix(".sha256")
    sha.write_text(f"{ex.SHA256}  exclusions.json\n")
    monkeypatch.setattr(ex, "FILE", path)
    with pytest.raises(ValueError, match="digest mismatch"):
        ex.verify()
    sha.write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  exclusions.json\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        ex.verify()


def _receipts(monkeypatch, root, *, bad_shape=False):
    for name, (_, key, expected) in ex._ARCHIVE.items():
        path = root / name / "complete.json"
        path.parent.mkdir(parents=True)
        digest = "0" * 64 if bad_shape and name == "rq2-score" else expected
        path.write_text(json.dumps({"files": {key: digest}}))
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        monkeypatch.setitem(ex._ARCHIVE, name, (pin, key, expected))


def test_archive_verification_is_explicit_and_read_only(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        ex.verify_archive(tmp_path)
    _receipts(monkeypatch, tmp_path)
    assert ex.verify_archive(tmp_path) == dict(
        ex.verify(), source="archive_match", archive_verified=True
    )
    assert len(list(tmp_path.rglob("*"))) == 4
    shapes = tmp_path / "rq2-main/shapes.json"
    shapes.write_text("[]")
    with pytest.raises(ValueError, match="digest mismatch"):
        ex.verify_archive(tmp_path)
    shapes.unlink()
    (tmp_path / "rq2-score/complete.json").write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        ex.verify_archive(tmp_path)


def test_archive_rejects_mismatched_bank_even_if_receipts_are_authentic(monkeypatch, tmp_path):
    _receipts(monkeypatch, tmp_path, bad_shape=True)
    with pytest.raises(ValueError, match="Archived RQ2 shapes"):
        ex.verify_archive(tmp_path)
