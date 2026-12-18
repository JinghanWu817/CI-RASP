"""Match random trees before naming. Both sides of a pair are retained."""

from collections import defaultdict
from itertools import accumulate
from . import trees
from .trees import NAMES


def _index(h):
    branch = [int(a < b) for a, b in zip(h, h[1:])] + [0]
    prior = list(accumulate(branch, initial=0))
    paths, levels, stack = [], defaultdict(list), []
    for s, ds in enumerate(h):
        del stack[ds - 1 :]
        paths.append(tuple(stack))
        if ds >= 4:
            levels[ds].append(s)
        stack.append(s)
    by = (defaultdict(list), defaultdict(list))
    for ds, peers in levels.items():
        for u in peers:
            for v in peers:
                # At least two distinct non-root target depths on both paths.
                if paths[u][-2] == paths[v][-2]:
                    continue
                depths = tuple(i for i in range(1, ds - 1) if paths[u][i] != paths[v][i])
                for i in depths:
                    for yes in (0, 1):
                        t = paths[u if yes else v][i]
                        if t >= u:
                            continue
                        # Match cumulative internal counts for JC and JI.
                        key = (u, t, ds, i + 1, branch[u], prior[u], prior[t], prior[-1])
                        by[yes][key].append((v, depths))
    return by


def _bind(hp, hn, key, rng, training):
    u, t, ds, dt, *_ = key
    src = rng.sample(NAMES, 2)
    allowed = [
        x
        for x in NAMES
        if x not in src and all(trees.train_allowed(s, x) == training for s in src)
    ]
    if len(allowed) < 4:
        raise RuntimeError("too few common name partners")
    dst = rng.sample(allowed, 4)
    other = rng.sample([x for x in NAMES if x not in dst + src], 34)
    shuffle = [0] + rng.sample([1, 2, 3], 3)
    rows = []
    for yes, h in ((1, hp), (0, hn)):
        v, depths = rng.choice(_index(h)[yes][key])
        i = dt - 1
        j = rng.choice([a for a in depths if a != i])
        a, b = (u, v) if yes else (v, u)

        def ancestor(node, level):
            return max(p for p in range(node) if h[p] == level + 1)

        cols = tuple(ancestor(node, level) for level in (i, j) for node in (a, b))
        targets = tuple(cols[p] for p in shuffle)
        first = tuple(yes if p in (0, 2) else 1 - yes for p in shuffle)
        assigned = dict(zip([u, v] + list(targets), src + dst))
        rest = iter(other)
        names = tuple(assigned[q] if q in assigned else next(rest) for q in range(40))
        rows.append(
            dict(
                levels=h,
                names=names,
                s=(u,) * 4 + (v,) * 4,
                t=targets * 2,
                y=first + tuple(1 - a for a in first),
            )
        )
    rng.shuffle(rows)
    return rows


def pairs(height, count, rng, excluded, training=True):
    """Greedy without replacement, conditioning only on symbolic features."""
    pending = (defaultdict(list), defaultdict(list))
    waiting = {}
    used = set()
    for idx in range(max(2000, 100 * count)):
        h = tuple(trees.draw_levels(height, rng))
        code = trees.shape_key(h)
        if code in excluded or code in used:
            continue
        used.add(code)
        keys = _index(h)
        choices = [
            (yes, key, p)
            for yes in (0, 1)
            for key in keys[yes]
            for p in pending[1 - yes].get(key, ())
            if p in waiting
        ]
        if choices:
            gaps = sorted({key[2] - key[3] for _, key, _ in choices})
            gap = rng.choice(gaps)
            yes, key, partner = rng.choice([x for x in choices if x[1][2] - x[1][3] == gap])
            prev = waiting.pop(partner)
            hp, hn = (h, prev) if yes else (prev, h)
            yield _bind(hp, hn, key, rng, training)
            count -= 1
            if not count:
                return
        else:
            waiting[idx] = h
            for yes in (0, 1):
                for key in keys[yes]:
                    pending[yes][key].append(idx)
    raise RuntimeError(f"unmatched quota {count} at height {height}")
