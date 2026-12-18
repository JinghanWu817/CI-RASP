"""Panel assignment on hand-written shapes without questions or labels."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from ci_rasp.data import View, shape_key
from ci_rasp.rq2.panels import _allocate, split
from ci_rasp.storage import fingerprint, identity, read


QUOTA = {"cross": 1, "boundary": 1}
EXPECTED = {(h, kind): 2 for h in (4, 5) for kind in QUOTA}


def _groups():
    # A chain with extra leaves at its tip and the remaining leaves at the root.
    # Only group membership and unordered shape matter to _allocate.
    groups = []
    for height, kind in EXPECTED:
        for _ in range(2):
            rows = []
            for i in (0, 1):
                n = 2 * len(groups) + i
                levels = tuple(range(1, height + 1)) + (height,) * n + (2,) * (40 - height - n)
                rows.append(View(levels, (), (), (), (), group=f"dev:{len(groups)}", kind=kind))
            groups.append(rows * (2 if kind == "boundary" else 1))
    return groups


def _panels(groups, seen=None, targets=("dw", "dv")):
    views = [row for group in groups for row in group]
    return _allocate(views, 1001, targets, EXPECTED, QUOTA, set() if seen is None else seen)


def test_disjoint_replayable_groups_and_private_manifest(tmp_path):
    groups = _groups()
    panels, manifest = _panels(groups)
    assert _panels(reversed(groups)) == (panels, manifest)
    assert not (set(manifest["dw"]["groups"]) & set(manifest["dv"]["groups"]))
    assert len({shape_key(v.levels) for panel in panels.values() for v in panel}) == 16
    for name, views in panels.items():
        assert Counter((max(v.levels), v.kind) for v in views) == {
            cell: 2 if cell[1] == "cross" else 4 for cell in EXPECTED
        }
        item = manifest[name].copy()
        assert item.pop("sha256") == fingerprint(item)
        assert set(item) == {"groups", "seed", "views"} and item["views"] == 12
    path = tmp_path / "panels.json"
    identity(path, manifest)
    assert read(path) == json.loads(json.dumps(manifest)) == manifest
    identity(path, manifest)
    with pytest.raises(ValueError):
        identity(path, dict(manifest, dw=manifest["dv"]))


def test_all_training_shapes_checked_even_outside_probe():
    groups = _groups()
    seen = set()
    _panels(groups, seen, targets=("probe",))
    assert len(seen) == 16
    with pytest.raises(ValueError, match="shape"):
        _panels(groups, seen)


def test_reject_broken_groups_and_source_counts():
    groups = _groups()
    with pytest.raises(ValueError, match="counts"):
        _panels(groups[:-1])
    with pytest.raises(ValueError, match="counterfactual"):
        _panels([*groups[:-1], groups[-1][:-1]])
    groups[-1][2] = replace(groups[-1][2], levels=groups[-1][1].levels)
    with pytest.raises(ValueError, match="mirrors"):
        _panels(groups)
    with pytest.raises(ValueError, match="2000"):
        split({"dev": groups[0], "train": groups[1]})
