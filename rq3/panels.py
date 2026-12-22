"""Matched RQ3 panels. No file I/O, model or tokenizer dependencies."""

from collections import defaultdict
from random import Random
from types import SimpleNamespace

from ci_rasp.data import trees
from ci_rasp.formats import FORMATS, parse, render

from .tree_core import excluded_shape, Question, Tree, paths, shape_key

MAX_STRUCTURES = 32


def _stream(seed, *parts):
    return Random("/".join(map(str, ("rq3", seed, *parts))))


def _natural(height, formats, excluded, block, seed):
    """One uniform assignment per candidate, then uniform among held-out quartets."""
    rng = _stream(seed, block, "tree")
    naming = _stream(seed, block, "names")
    for _ in range(MAX_STRUCTURES):
        h = trees.draw_levels(height, rng)
        if excluded_shape(shape_key(h), excluded):
            continue
        names = naming.sample(trees.NAMES, len(h))
        options = list(trees.four_targets(h, names, training=False))
        if options:
            s, targets = _stream(seed, block, "query").choice(options)
            queries = tuple(
                Question(str(i), "natural", s, t, bool(i % 2), formats)
                for i, t in enumerate(targets)
            )
            return (Tree("base", h, queries, {}),), names
    raise RuntimeError(f"{block}: no legal quartet within {MAX_STRUCTURES} proposals")


def _cuts(h, yes):
    """A promoted sibling forest closes t early without changing leaf flags."""
    nodes = paths(h)
    for i in range(2, len(h) - 1):
        depth = h[i] - 1
        if depth < 2 or h[i - 1] < h[i]:
            continue
        t = nodes[i][depth - 1]
        end = next((k for k in range(i + 1, len(h)) if h[k] <= depth), len(h))
        for j in range(i + 1, end):
            if h[j] != depth + 1 or h[j - 1] <= h[j]:
                continue
            for s in range(j + 1, end):
                if h[s] < depth + 2:
                    continue
                for v, level in enumerate(h):
                    if level != h[s]:
                        continue
                    if yes and t not in nodes[v]:
                        yield i, j, s, t, v, nodes[v][depth - 1]
                    elif not yes and t < v < i:
                        # The last root promoted within [i, j) takes the suffix.
                        w = max(k for k in range(i, j) if h[k] == depth + 1)
                        yield i, j, s, t, v, w


def _paired(height, yes, excluded, block, seed):
    """Match all RQ2 Cross focus cues and the complete preorder name sequence."""
    rng = _stream(seed, block, "tree")
    for _ in range(MAX_STRUCTURES):
        h = trees.draw_levels(height, rng)
        key = shape_key(h)
        if excluded_shape(key, excluded):
            continue
        cuts = defaultdict(list)
        for i, j, *query in _cuts(h, yes):
            cuts[i, j].append(query)
        if not cuts:
            continue
        i, j = rng.choice(list(cuts))
        flipped = h[:i] + tuple(x - 1 for x in h[i:j]) + h[j:]
        if max(flipped) != height:
            continue
        other_key = shape_key(flipped)
        if other_key == key or excluded_shape(other_key, excluded):
            continue
        s, t, v, other = _stream(seed, block, "query").choice(cuts[i, j])
        base, twin = (h, flipped) if yes else (flipped, h)
        return (
            Tree(
                "base",
                base,
                (
                    Question("anchor", "anchor", s, t, yes),
                    Question("source", "source", v, t, not yes),
                    Question("target", "target", s, other, not yes),
                ),
                {},
            ),
            Tree("twin", twin, (Question("anchor", "tree", s, t, not yes),), {}),
        )
    raise RuntimeError(f"{block}: no matched flip within {MAX_STRUCTURES} proposals")


def _legal_names(size, edges, rng, *, equal_width=False):
    """Randomly bind the most constrained slots first, then fill unused slots."""
    neighbors = defaultdict(set)
    for s, t in edges:
        neighbors[s].add(t)
        neighbors[t].add(s)
    order = sorted(neighbors)
    rng.shuffle(order)
    order.sort(key=lambda i: -len(neighbors[i]))
    chosen = {}

    def bind(k):
        if k == len(order):
            return True
        node = order[k]
        partners = [chosen[i] for i in neighbors[node] if i in chosen]
        candidates = [
            name
            for name in trees.NAMES
            if name not in chosen.values()
            and (not equal_width or len(name) == 3)
            and not any(trees.train_allowed(name, other) for other in partners)
        ]
        rng.shuffle(candidates)
        for name in candidates:
            chosen[node] = name
            if bind(k + 1):
                return True
            del chosen[node]
        return False

    if not bind(0):
        raise ValueError("no legal held-out name assignment")
    rest = [name for name in trees.NAMES if name not in chosen.values()]
    rng.shuffle(rest)
    return [chosen[i] if i in chosen else rest.pop() for i in range(size)]


def _questions(block, variants, common):
    seen, records = set(), []
    for tree in variants:
        h = tree.levels
        parents = paths(h)
        meta = dict(
            common,
            block=block,
            variant=tree.variant,
            levels=list(h),
            h=max(h),
            shape=shape_key(h),
            batch=common.get("batch", 0),
            first=common.get("first", ""),
        )
        for q in tree.questions:
            s, t = q.s, q.t
            if (tree.variant, q.query) in seen or s == t:
                raise ValueError(f"{block}: duplicate or self query")
            seen.add((tree.variant, q.query))
            # Independent parent-pointer and subtree-interval oracles.
            end = next((j for j in range(t + 1, len(h)) if h[j] <= h[t]), len(h))
            if q.yes != (t in parents[s][:-1]) or q.yes != (t < s < end):
                raise ValueError(f"{block}/{tree.variant}/{q.query}: label mismatch")
            lca = len(set(parents[s]) & set(parents[t]))
            r = h[s] - h[t]
            row = meta.copy()
            row.update(
                query=q.query,
                kind=q.kind,
                s=s,
                t=t,
                answer="Yes" if q.yes else "No",
                side=q.side,
                r=r,
                src_depth=h[s],
                dst_depth=h[t],
                span=s - t,
                lca=lca,
                dist=h[s] + h[t] - 2 * lca,
            )
            records.append((row, q.formats))
    return records


def _expand(records, names):
    if len(set(names)) != len(names) or not set(names).issubset(trees.NAMES):
        raise ValueError("invalid or duplicate name")
    result = []
    for row, formats in records:
        src, dst = names[row["s"]], names[row["t"]]
        if len(names) != len(row["levels"]) or trees.train_allowed(src, dst):
            raise ValueError("invalid name count or query outside the held-out partition")
        result.extend(dict(row, names=names, src=src, dst=dst, fmt=f) for f in formats)
    return result


def _commit(seed, block, variants, excluded, common, *, names=None):
    records = _questions(block, variants, common)
    keys = {row["shape"] for row, _ in records}
    if any(excluded_shape(key, excluded) for key in keys):
        raise ValueError(f"{block}: shape overlap")
    if names is None:
        edges = sorted({(row["s"], row["t"]) for row, _ in records})
        names = _legal_names(len(variants[0].levels), edges, _stream(seed, block, "names", 0))
    result = _expand(records, names)
    names = result[0]["names"]
    for tree in variants:
        view = SimpleNamespace(levels=tree.levels, names=names)
        for fmt in FORMATS:
            if parse(render(view, fmt), fmt) != (tree.levels, tuple(names)):
                raise ValueError(f"{block}/{tree.variant}: {fmt} round trip failed")
    excluded.update(keys)
    return result


def generate(seed: int, calibration: bool, excluded: set, *, small=False):
    """Generate base panels. Share exclusions across calibration, test and NCBI."""
    if type(seed) is not int or seed < 0 or not isinstance(excluded, set):
        raise ValueError("a non-negative seed and mutable exclusion set are required")
    split = "calibration" if calibration else "test"
    compact = calibration or small
    counts = {
        "natural": 1 if small else (2 if calibration else 50),
        "paired": 1 if compact else 10,
        "extra": 0 if calibration else (1 if small else 190),
    }
    for panel, count in counts.items():
        for height in trees.HEIGHTS:
            prefix = f"{split}-{panel}-h{height}"
            signs = [height % 2] if compact else [0, 1] * 5
            _stream(seed, prefix, "signs").shuffle(signs)
            for i in range(count):
                block = f"{prefix}-{i:03d}"
                common = dict(split=split, panel=panel)
                names = None
                if panel == "paired":
                    variants = _paired(height, bool(signs[i]), excluded, block, seed)
                else:
                    formats = ("A", "H") if panel == "extra" else FORMATS
                    variants, names = _natural(height, formats, excluded, block, seed)
                    if panel == "extra":
                        common.update(batch=1 + i // 5)
                yield from _commit(seed, block, variants, excluded, common, names=names)
