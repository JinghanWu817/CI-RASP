"""Executable decision procedures on the three cue families.

These are reference algorithms. Python execution time is not RASP depth.
"""

from .data import View
from .formats import FORMATS, render, parse, lex, encode
from .scoring import rules


def decide(body, fmt, s, t):
    if s == t:
        raise ValueError("Only strict, distinct-endpoint queries enter this study")
    tokens = list(lex(body, fmt))
    ids = [v for _, v in tokens if v is not None]
    if s not in ids or t not in ids:
        raise ValueError("Unknown endpoint")
    if fmt in ("N", "NH"):
        return ids.index(t) < ids.index(s) < len(ids) - 1 - ids[::-1].index(t)
    if fmt in ("H", "MD", "JI"):
        levels = []
        for line in body.splitlines():
            if fmt == "JI" and not line.lstrip().startswith('"id"'):
                continue
            if fmt == "H" and line.lstrip().startswith("</"):
                continue
            spaces = len(line) - len(line.lstrip())
            levels.append(1 + ((spaces - 2) // 4 if fmt == "JI" else spaces // 2))
        a, b = ids.index(t), ids.index(s)
        return a < b and min(levels[a + 1 : b + 1]) > levels[a]
    stack = []
    for literal, name in tokens:
        if name == s:
            return t in stack
        if name is not None:
            stack.append(name)
        elif literal in ("</", "}"):
            stack.pop()
    raise ValueError("Missing source")


def demo():
    """Check all 30 ordered pairs on a hand-written six-node tree."""
    v = View((1, 2, 3, 3, 2, 3), ("v17", "v03", "v42", "v28", "v11", "v35"), (2,), (1,), (1,))
    parents = (-1, 0, 1, 1, 0, 4)
    lengths = {}
    for fmt in FORMATS:
        body = render(v, fmt)
        if parse(body, fmt) != (v.levels, v.names):
            raise ValueError("Round trip failed")
        lengths[fmt] = len(encode(v, fmt)[0])
        for i, s in enumerate(v.names):
            path = set()
            k = i
            while parents[k] != -1:
                k = parents[k]
                path.add(k)
            for j, t in enumerate(v.names):
                if i != j and decide(body, fmt, s, t) != (j in path):
                    raise ValueError(f"Wrong prediction in {fmt} for {s}, {t}")
    return dict(
        example_queries_checked=30 * len(FORMATS),
        lexical_lengths=lengths,
        directions={k: sum(row[k] != "-" for row in rules()) for k in ("RoPE", "NoPE", "v2")},
    )
