"""Checks independent of the sampling strategy. No dependence on model outputs."""

from collections import Counter, defaultdict
from itertools import groupby

from .trees import HEIGHTS, PI, View, ancestry, shape_key, train_allowed

MATCHED = {"train", "dev", "alternate", "llm_pairs"}
PANELS = {"dev4", "fresh", "test", "llm"}
HELD_OUT = {"test", "llm", "llm_pairs"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _focus(v):
    """Non-closing focus cues, including cumulative counts for JSON."""
    h = v.levels
    s, t = v.s[0], v.t[0]
    internal = [int(b > a) for a, b in zip(h, h[1:])] + [0]
    return s, t, h[s], h[t], internal[s], sum(internal[:s]), sum(internal[:t]), sum(internal)


def _mirrored_events(v):
    """DFS event offsets for opening the source and closing the target."""
    s, t = v.s[0], v.t[0]
    h = v.levels
    end = next((j for j in range(t + 1, 40) if h[j] <= h[t]), 40)
    return 2 * s - h[s] + 1, 2 * end - h[t]


def _queries(v):
    return tuple((v.names[s], v.names[t]) for s, t in zip(v.s, v.t))


def _row(v, split):
    n = 8 if split in MATCHED else 4
    _require(
        all(type(x) is tuple for x in (v.levels, v.names, v.s, v.t, v.y)),
        "expected immutable columns",
    )
    paths = ancestry(v.levels)
    _require(
        len(v.names) == len(set(v.names)) == 40 and all(x in PI for x in v.names),
        "expected 40 unique concept names",
    )
    _require(
        len(v.s) == len(v.t) == len(v.y) == n
        and all(type(x) is int and 0 <= x < 40 for x in v.s + v.t)
        and all(type(y) is int and y in (0, 1) for y in v.y),
        "invalid query block",
    )
    _require(len(set(_queries(v))) == n, "duplicate query")
    _require(
        all(train_allowed(a, b) == (split not in HELD_OUT) for a, b in _queries(v)),
        "wrong endpoint partition",
    )
    expected = tuple(int(t in paths[s]) for s, t in zip(v.s, v.t))
    _require(v.y == expected and sum(expected) == n // 2, "wrong labels or label imbalance")
    if split in PANELS:
        a, b, c, d = v.t
        h = v.levels
        _require(
            v.kind == split
            and len(set(v.s)) == 1
            and 0 < a < b < c < d < v.s[0]
            and h[a] == h[b] == h[c] - 1 == h[d] - 1
            and all(h[t + 1] > h[t] for t in v.t)
            and v.y == (0, 1, 0, 1),
            "invalid paired-distractor panel",
        )
        return
    _require(sum(s < t for s, t in zip(v.s, v.t)) == 2, "order histogram must be 2:4:2")
    if v.kind == "direction":
        pairs = set(zip(v.s, v.t))
        _require(
            split == "alternate"
            and any(s == 0 for s in v.s)
            and sum((t, s) in pairs for s, t in pairs) == 4,
            "missing reversals",
        )
        return
    for endpoints in (v.s, v.t):
        balance = Counter()
        for endpoint, y in zip(endpoints, v.y):
            balance[endpoint] += 2 * y - 1
        _require(not any(balance.values()), "single-endpoint label imbalance")
    if v.kind in {"cross", "llm_pairs"}:
        _require(
            v.s == (v.s[0],) * 4 + (v.s[4],) * 4
            and v.levels[v.s[0]] == v.levels[v.s[4]]
            and v.t[:4] == v.t[4:]
            and len(set(v.t)) == 4,
            "invalid Cross table",
        )
        by_label = [
            sorted(v.levels[t] for t, y in zip(v.t[:4], v.y[:4]) if y == label) for label in (0, 1)
        ]
        _require(
            by_label[0] == by_label[1] and len(set(by_label[0])) == 2, "Cross depth imbalance"
        )
    elif v.kind == "boundary":
        _require(
            len(set(v.s)) == 4
            and v.t == v.t[:2] * 4
            and all(a == b for a, b in zip(v.s[::2], v.s[1::2])),
            "invalid Boundary table",
        )
    else:
        _require(split == "alternate" and v.kind == "hard", "unknown group type")
        _require(
            any(
                s == u and y and not z and a < b < s and v.levels[a] + 1 == v.levels[b]
                for s, a, y in zip(v.s, v.t, v.y)
                for u, b, z in zip(v.s, v.t, v.y)
            ),
            "missing near distractor",
        )


def _mirror(old, new):
    paths = ancestry(old.levels)
    children = defaultdict(list)
    for i in range(1, 40):
        children[paths[i][-1]].append(i)

    def visit(i):
        yield i
        for child in reversed(children[i]):
            yield from visit(child)

    ix = list(visit(0))
    _require(
        new.names == tuple(old.names[i] for i in ix)
        and new.y == old.y
        and new.levels == tuple(old.levels[i] for i in ix),
        "invalid mirror",
    )


def validate(views: list[View], split: str) -> None:
    """Reject malformed blocks, repeated shapes and corrupted counterfactuals."""
    _require(split in MATCHED | PANELS and bool(views), "unknown split or empty bank")
    seen, groups, heights = set(), set(), Counter()
    anchors = Counter()
    for group, rows in groupby(views, lambda v: v.group):
        rows = list(rows)
        _require(isinstance(group, str) and group and group not in groups, "bad group ID or order")
        owner = "train" if split == "alternate" else split
        _require(group.startswith(owner + ":"), "group does not belong to requested split")
        groups.add(group)
        for row in rows:
            _row(row, split)
            heights[max(row.levels)] += 1
        keys = [shape_key(v.levels) for v in rows]
        _require(seen.isdisjoint(keys), "repeated shape outside group")
        seen.update(keys)
        if split in PANELS:
            _require(len(rows) == 1, "panel requires one tree per group")
            continue
        _require(
            len(rows) in ((2,) if split == "llm_pairs" else (2, 4))
            and len(set(keys)) == 2
            and keys[:2] == keys[-2:]
            and len({max(r.levels) for r in rows}) == 1,
            "invalid matched shapes",
        )
        if split == "alternate":
            continue
        a, b = rows[:2]
        kind = "llm_pairs" if split == "llm_pairs" else ("cross" if len(rows) == 2 else "boundary")
        _require(
            all(
                v.kind == kind and _queries(v) == _queries(a) and set(v.names) == set(a.names)
                for v in rows
            ),
            "changed literal queries",
        )
        _require(
            _focus(a) == _focus(b) and a.y == tuple(1 - y for y in b.y),
            "invalid focus matching or inversion",
        )
        if split == "llm_pairs":
            anchors[max(a.levels)] += 2 * a.y[0] - 1
        if len(rows) == 4:
            _mirror(a, rows[2])
            _mirror(b, rows[3])
            _require(
                _mirrored_events(rows[2]) == _mirrored_events(rows[3]),
                "unequal mirrored event positions",
            )
    _require(
        set(heights) == set(HEIGHTS) and len(set(heights.values())) == 1,
        "expected equal counts at heights 4..8",
    )
    _require(
        all(abs(n) <= 1 for n in anchors.values()) and abs(sum(anchors.values())) <= 1,
        "paired anchor label imbalance",
    )
