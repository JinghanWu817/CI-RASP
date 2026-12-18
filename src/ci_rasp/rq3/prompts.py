"""Query-blind serialization and deterministic, complete assessment blocks."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile


NATIVE = ("N", "NH", "H", "JI", "MD", "A", "JC", "JF")
XML = ("A", "H", "N", "NH")
PANELS = {
    "tree": (4, NATIVE),
    "paired": (4, NATIVE),
    "hibench": (1, ("edge", "hierarchy")),
    "branching": (None, ("E", "G")),
    "branching_xml": (2, XML),
    "schema": (4, XML),
}


def canonical(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def request(panel, block, fmt, index, system, content, answer, **metadata):
    """Keep the evaluation key separate from the exact messages sent to the model."""
    row = dict(
        panel=panel,
        block=str(block),
        fmt=fmt,
        index=index,
        answer=answer,
        messages=[dict(role="system", content=system), dict(role="user", content=content)],
        metadata=metadata,
    )
    return dict(id=digest(row), **row)


def check_items(items):
    seen = set()
    blocks = defaultdict(set)
    expected = {}
    for row in items:
        key = row["panel"], row["block"], row["fmt"], row["index"]
        if row["id"] != digest({k: v for k, v in row.items() if k != "id"}):
            raise ValueError("Manifest digest mismatch")
        if key in seen or row["fmt"] not in PANELS[row["panel"]][1]:
            raise ValueError("Invalid format or repeated question")
        seen.add(key)
        blocks[key[:2]].add(key[2:])
        q_key = key[:2] + key[3:]
        if expected.setdefault(q_key, row["answer"]) != row["answer"]:
            raise ValueError("Answer changed across formats")
    if not blocks:
        raise ValueError("Empty manifest")
    for (panel, _), block in blocks.items():
        n, formats = PANELS[panel]
        if n is None:
            n = len(block) // len(formats)
        if block != {(fmt, i) for fmt in formats for i in range(n)}:
            raise ValueError("Incomplete assessment block")


def write_items(path, items, seed):
    """Shuffle blocks and their questions, keeping the entire block on one worker."""
    groups = defaultdict(list)
    for row in items:
        groups[row["panel"], row["block"]].append(row)
    check_items(r for group in groups.values() for r in group)
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as fp:
        tmp = Path(fp.name)
        for key in keys:
            rng.shuffle(groups[key])
            for row in groups[key]:
                fp.write(canonical(row) + "\n")
    try:
        path.hardlink_to(tmp)  # atomic publish, existing manifests are never overwritten
    finally:
        tmp.unlink()
    return sum(map(len, groups.values()))


def read_items(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    check_items(rows)
    return rows


def tree_items(views, prompt, paired=False):
    from ci_rasp.formats import render

    panel = "paired" if paired else "tree"
    for block, parts in enumerate(tree_blocks(views, paired)):
        for fmt in NATIVE:
            q = 0
            for view, indexes in parts:
                body = render(view, fmt)
                for j in indexes:
                    src, dst = view.names[view.s[j]], view.names[view.t[j]]
                    content = prompt["user"].format(body=body, src=src, dst=dst)
                    yield request(
                        panel,
                        block,
                        fmt,
                        q,
                        prompt["system"],
                        content,
                        "Yes" if view.y[j] else "No",
                        src=src,
                        dst=dst,
                        height=max(view.levels),
                        kb=digest(body),
                    )
                    q += 1


def tree_blocks(views, paired=False):
    if not paired:
        for view in views:
            if (
                len(view.y) != 4
                or sum(view.y) != 2
                or len(set(view.s)) != 1
                or len(set(view.t)) != 4
            ):
                raise ValueError("Expected fixed-source four-question blocks")
            yield [(view, range(4))]
        return
    groups = defaultdict(list)
    for view in views:
        groups[view.group].append(view)
    for name, group in groups.items():
        if not name or len(group) != 2:
            raise ValueError("Expected two related trees per paired group")
        a, b = group

        def question(v, i):
            return v.names[v.s[i]], v.names[v.t[i]]

        src, dst = question(a, 0)

        def find(view, predicate):
            for j, y in enumerate(view.y):
                if y != a.y[0] and predicate(*question(view, j)):
                    return j
            raise ValueError("Counterfactual block lacks a required label flip")

        i = find(a, lambda s, t: s != src and t == dst)
        peers = {a.names[k] for k in a.t if a.levels[k] == a.levels[a.t[0]]}
        j = find(a, lambda s, t: s == src and t != dst and t in peers)
        k = find(b, lambda s, t: s == src and t == dst)
        yield [(a, (0, i, j)), (b, (k,))]
