"""Sampling, canonical tree codes and split-safe concept names."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from random import Random

HEIGHTS = tuple(range(4, 9))
NAMES = tuple(f"v{i:02d}" for i in range(128))


@dataclass(frozen=True)
class View:
    """One query-independent tree and one block of (source, target, answer)."""

    levels: tuple[int, ...]
    names: tuple[str, ...]
    s: tuple[int, ...]
    t: tuple[int, ...]
    y: tuple[int, ...]
    group: str = ""
    kind: str = ""


def _priority(domain, value):
    return sha256(f"tree40native/v2/{domain}/{value}".encode("ascii")).digest()


ALPHABET = tuple(sorted(NAMES, key=lambda x: _priority("name", x)))
PI = {x: i for i, x in enumerate(ALPHABET)}
TRAIN_XOR = frozenset(sorted(range(1, 128), key=lambda k: _priority("xor", k))[:64])


def train_allowed(s: str, t: str) -> bool:
    """Each name has 64 training partners and 63 held-out partners."""
    if s not in PI or t not in PI or s == t:
        raise ValueError("expected distinct names from the 128-name pool")
    return (PI[s] ^ PI[t]) in TRAIN_XOR


def rename(views: list[View], seed: int) -> list[View]:
    """Use a shared fixed-point-free bijection preserving every pair's split."""
    delta = Random(seed).randrange(1, 128)
    return [replace(v, names=tuple(ALPHABET[PI[x] ^ delta] for x in v.names)) for v in views]


@lru_cache(maxsize=None)
def _ways(height, last, left, full):
    if left == 0:
        return int(full)
    if not full and last + left < height:
        return 0
    return sum(
        _ways(height, d, left - 1, full or d == height)
        for d in range(2, min(height, last + 1) + 1)
    )


def draw_levels(height, rng):
    """Uniform proposal on ordered trees of exact height, before rejection."""
    if height not in HEIGHTS:
        raise ValueError("height must be 4..8")
    rank = rng.randrange(_ways(height, 1, 39, False))
    levels = [1]
    full = False
    for left in range(38, -1, -1):
        for d in range(2, min(height, levels[-1] + 1) + 1):
            count = _ways(height, d, left, full or d == height)
            if rank < count:
                levels.append(d)
                full |= d == height
                break
            rank -= count
    return tuple(levels)


def ancestry(levels):
    """For each preorder index, return its strict ancestors, root first."""
    if (
        len(levels) != 40
        or any(type(d) is not int for d in levels)
        or levels[0] != 1
        or max(levels) not in HEIGHTS
        or any(not 2 <= d <= prev + 1 for prev, d in zip(levels, levels[1:]))
    ):
        raise ValueError("invalid preorder of a 40-node tree of height 4..8")
    path, result = [], []
    for i, d in enumerate(levels):
        del path[d - 1 :]
        result.append(tuple(path))
        path.append(i)
    return result


def shape_key(levels) -> str:
    """Canonical unordered rooted shape, including all repeated child subtrees."""
    paths = ancestry(levels)
    codes = [[] for _ in levels]
    for i in range(39, 0, -1):
        children = "".join(sorted(codes[i], reverse=True))
        codes[paths[i][-1]].append("1" + children + "0")
    root = "1" + "".join(sorted(codes[0], reverse=True)) + "0"
    return f"{int(root, 2):020x}"


def four_targets(h, names, training):
    """Same-source paired distractors at two consecutive target depths."""
    path = {}
    for s, depth in enumerate(h):

        def legal(t):
            return h[t + 1] > h[t] and train_allowed(names[s], names[t]) == training

        for d in range(2, depth - 1):
            b, e = path[d], path[d + 1]
            if not legal(b) or not legal(e):
                continue
            for a in range(1, b):
                if h[a] == d and legal(a):
                    for c in range(b + 1, e):
                        if h[c] == d + 1 and legal(c):
                            yield s, (a, b, c, e)
        path[depth] = s
