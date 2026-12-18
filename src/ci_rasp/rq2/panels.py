"""Split existing matched views into disjoint selection and validation panels."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from ..data import HEIGHTS, shape_key, validate
from ..policy import study
from ..storage import fingerprint


# Group counts at each exact height, before splitting. Each Cross group
# contains two views. Boundary groups include both mirrors and contain four.
SOURCE = {"dev": {"cross": 100, "boundary": 50}, "train": {"cross": 600, "boundary": 100}}
QUOTA = {"cross": 50, "boundary": 25}


def _allocate(views, seed, targets, expected, quota, seen):
    groups, strata = {}, defaultdict(list)
    for group, rows in groupby(views, key=lambda v: v.group):
        rows = list(rows)
        cell = (max(rows[0].levels), rows[0].kind)
        size = {"cross": 2, "boundary": 4}.get(cell[1])
        if (
            group in groups
            or len(rows) != size
            or any((max(v.levels), v.kind) != cell for v in rows)
        ):
            raise ValueError("Incomplete or mixed counterfactual group")
        keys = [shape_key(v.levels) for v in rows]
        if len(set(keys)) != 2 or keys[:2] != keys[-2:] or seen.intersection(keys):
            raise ValueError("Repeated tree shape across groups or invalid mirrors")
        seen.update(keys)
        groups[group] = rows
        strata[cell].append(group)
    if {cell: len(ids) for cell, ids in strata.items()} != expected:
        raise ValueError("Incorrect matched group counts by height and family")

    rng = np.random.Generator(np.random.PCG64(seed))
    selected = {target: [] for target in targets}
    for cell in sorted(strata):
        size = quota[cell[1]]
        ids = sorted(strata[cell])
        if len(ids) < size * len(targets):
            raise ValueError("Insufficient complete groups in stratum")
        order = rng.permutation(len(ids))
        for i, target in enumerate(targets):
            selected[target].extend(ids[k] for k in order[i * size : (i + 1) * size])

    panels, manifest = {}, {}
    for target, ids in selected.items():
        panels[target] = [view for gid in ids for view in groups[gid]]
        item = dict(seed=seed, groups=ids, views=len(panels[target]))
        manifest[target] = dict(**item, sha256=fingerprint(item))
    return panels, manifest


def split(sets):
    """Return views for the worker and a local, replayable group assignment."""
    seeds = study()["seeds"]
    seen = set()
    panels, manifest = {}, {"version": 1}
    for name, count, key, targets in (
        ("dev", 2000, "panel_seed", ("dw", "dv")),
        ("train", 8000, "probe_seed", ("probe",)),
    ):
        if name not in sets or len(sets[name]) != count:
            raise ValueError(f"Expected {count} matched {name} views")
        views = sets[name]
        validate(views, name)
        expected = {(h, kind): n for h in HEIGHTS for kind, n in SOURCE[name].items()}
        rows, index = _allocate(views, seeds[key], targets, expected, QUOTA, seen)
        panels.update(rows)
        manifest.update(index)
    if any(len(panel) != 1000 for panel in panels.values()):
        raise ValueError("Expected 1,000 views per binding panel")
    return panels, manifest
