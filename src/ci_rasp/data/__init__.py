"""Synthetic CI generators. Callers own storage and all access controls."""

from __future__ import annotations

from random import Random

from . import boundary, cross
from .audit import HELD_OUT, PANELS, validate
from .supplement import alternate
from .trees import (
    HEIGHTS,
    NAMES,
    View,
    draw_levels,
    four_targets,
    rename,
    shape_key,
    train_allowed,
)

__all__ = ["View", "generate", "validate", "alternate", "rename", "shape_key", "train_allowed"]


def _panels(height, n, training, rng, used):
    for _ in range(max(5000, n * 500)):
        levels = draw_levels(height, rng)
        key = shape_key(levels)
        if key in used:
            continue
        names = tuple(rng.sample(NAMES, 40))
        choices = list(four_targets(levels, names, training))
        if choices:
            s, targets = rng.choice(choices)
            used.add(key)
            yield dict(levels=levels, names=names, s=(s,) * 4, t=targets, y=(0, 1, 0, 1))
            n -= 1
            if not n:
                return
    raise RuntimeError(f"unmet panel quota at height {height}")


def _quota(split, count, height):
    """Count Cross pairs, Boundary quartets and independent trees per height."""
    if split not in PANELS | {"llm_pairs", "train", "dev"} or height not in HEIGHTS:
        raise ValueError("unknown data split or height")
    unit = 5 if split in PANELS else (10 if split == "llm_pairs" else 20)
    if type(count) is not int or count <= 0 or count % unit:
        raise ValueError(f"{split} count must be a positive multiple of {unit}")
    per_height = count // 5
    if split in PANELS:
        return 0, 0, per_height
    if split == "llm_pairs":
        return per_height // 2, 0, 0
    if per_height == 4:
        # Tiny unit fixture only. Both families at every height require 40 views.
        quartets = int(height != HEIGHTS[0])
    else:
        fraction = 4 if split == "train" else 2
        quartets = max(1, (per_height // 4 + fraction // 2) // fraction)
    return (per_height - 4 * quartets) // 2, quartets, 0


def _anchor_schedule(n, height, rng):
    """The paired prompt has one anchor and three flips. Balance anchor signs."""
    answers = [0, 1] * (n // 2)
    if n % 2:
        answers.append(height % 2)
    rng.shuffle(answers)
    return answers


def generate(split: str, count: int, seed: int, excluded: set | None = None) -> list[View]:
    """Produce exactly count views. Commit accepted shape keys only after validation."""
    if type(seed) is not int or seed < 0:
        raise ValueError("expected a non-negative integer seed")
    rng, used = Random(seed), set(excluded or ())
    groups = []
    for height in HEIGHTS:
        pairs, quartets, trees = _quota(split, count, height)
        if trees:
            for row in _panels(height, trees, split not in HELD_OUT, rng, used):
                groups.append((split, [row]))
            continue
        if pairs:
            anchors = _anchor_schedule(pairs, height, rng) if split == "llm_pairs" else None
            for i, rows in enumerate(
                cross.pairs(height, pairs, rng, used, training=split not in HELD_OUT)
            ):
                if anchors is not None and rows[0]["y"][0] != anchors[i]:
                    rows.reverse()
                used.update(shape_key(r["levels"]) for r in rows)
                groups.append(("cross" if split != "llm_pairs" else split, rows))
        for _ in range(quartets):
            rows = boundary.generate(height, rng, used)
            used.update(shape_key(r["levels"]) for r in rows)
            groups.append(("boundary", rows))
    rng.shuffle(groups)
    views = [
        View(**row, group=f"{split}:{i}", kind=kind)
        for i, (kind, rows) in enumerate(groups)
        for row in rows
    ]
    validate(views, split)
    if excluded is not None:
        excluded.update(used)
    return views
