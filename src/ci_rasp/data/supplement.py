"""Query-only second pass on the intact training trees."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .audit import validate
from .trees import PI, TRAIN_XOR, View, ancestry, train_allowed


def _direction(v, rng):
    """Add two reversible pairs (root and non-root) to four intact questions."""
    roots = [i for i in range(1, 40) if train_allowed(v.names[i], v.names[0])]
    if not roots:
        return None
    root_src = int(rng.choice(roots))
    pos = [(s, t) for s, t, y in zip(v.s, v.t, v.y) if y]
    after = [(s, t) for s, t, y in zip(v.s, v.t, v.y) if not y and s > t]
    rng.shuffle(pos)
    s, t = pos[0]
    return [(root_src, 0), (0, root_src), (s, t), (t, s), *pos[1:3], *after]


def _hard(v, rng):
    """Match a farther true ancestor against a nearer off-path target.

    Boolean matrix products identify pairs of targets admitting one source
    inside the first scope and to the right or left of the second.
    """
    h = np.asarray(v.levels)
    k = np.arange(40)
    ids = np.array([PI[n] for n in v.names])
    permitted = np.array([i in TRAIN_XOR for i in range(128)])
    prior = k[:, None] > k
    end = np.where(prior & (h[:, None] <= h), k[:, None], 40).min(axis=0)
    legal = (h[:, None] > h) & (h > 1) & permitted[ids[:, None] ^ ids] & (end > k + 1)
    pos = legal & prior & (k[:, None] < end)
    right = legal & (k[:, None] >= end)
    left = legal & ~prior
    after = pos.T @ right
    before = pos.T @ left
    aa, bb = np.where(after & (h == h[:, None] + 1) & (k > k[:, None]))

    def choose(mask):
        return int(rng.choice(np.flatnonzero(mask)))

    for scheme in rng.permutation(2):
        for j in rng.permutation(len(aa)):
            a, b = int(aa[j]), int(bb[j])
            if scheme == 0:
                # One source answers four questions. Two others balance targets.
                for s in rng.permutation(np.flatnonzero(pos[:, a] & right[:, b])):
                    xx = right[s] & before[:, a] & (h == h[a])
                    zz = pos[s] & before[b, :] & (h == h[b])
                    if xx.any() and zz.any():
                        x, z = choose(xx), choose(zz)
                        u = choose(pos[:, x] & left[:, a])
                        w = choose(pos[:, b] & left[:, z])
                        return [(s, a), (s, b), (s, x), (s, z), (u, x), (u, a), (w, b), (w, z)]
            else:
                # Four sources form a cycle. Each target is true exactly once.
                cc, dd = np.where(before[b, :, None] & before & after[:, a])
                for i in rng.permutation(len(cc)):
                    c, d = cc[i], dd[i]
                    options = [
                        pos[:, a] & right[:, b],
                        pos[:, b] & left[:, c],
                        pos[:, c] & left[:, d],
                        pos[:, d] & right[:, a],
                    ]
                    for _ in range(3):
                        u, w, x, z = map(choose, options)
                        if len({u, w, x, z}) == 4:
                            return [(u, a), (u, b), (w, b), (w, c), (x, c), (x, d), (z, d), (z, a)]
    return None


def alternate(views: list[View], seed: int) -> list[View]:
    """Return an aligned second pass, preserving every tree byte and group ID."""
    validate(views, "train")
    rng = np.random.Generator(np.random.PCG64(seed))
    strata = defaultdict(dict)
    for v in views:
        strata[v.kind, max(v.levels)][v.group] = None
    direction = set()
    for stratum in strata.values():
        groups = list(stratum)
        rng.shuffle(groups)
        direction.update(groups[: (len(groups) + 1) // 2])
    result = []
    for v in views:
        kind, build = ("direction", _direction) if v.group in direction else ("hard", _hard)
        entries = build(v, rng)
        if entries is None:
            result.append(v)
            continue
        rng.shuffle(entries)
        paths = ancestry(v.levels)
        s, t = (tuple(map(int, col)) for col in zip(*entries))
        y = tuple(int(b in paths[a]) for a, b in zip(s, t))
        result.append(replace(v, s=s, t=t, y=y, kind=kind))
    validate(result, "alternate")
    return result
