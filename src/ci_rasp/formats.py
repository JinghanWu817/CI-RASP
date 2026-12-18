"""Eight canonical, lossless, query-independent renderers and the lexical interface.

No code in render() or lex() reads a label or query. Name and literal are
separate channels. Padding is 0 for both. The order is part of the model ABI.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np

FORMATS = ("N", "NH", "H", "JI", "MD", "A", "JC", "JF")
XML = frozenset({"N", "NH", "H", "A"})
NAMES = tuple(f"v{i:02d}" for i in range(128))
NAME = {s: i for i, s in enumerate(NAMES, 1)}
LITERALS = tuple(" " * n for n in (0, 1, *range(2, 31, 2))) + (
    "\n",
    '<node id="',
    '">',
    "</",
    "node",
    ">",
    "<",
    "{",
    "}",
    "[",
    "]",
    ":",
    ",",
    '"id"',
    '"children"',
    "- ",
    "ID",
    "src=",
    " dst=",
    " ?\n",
)
TOKEN = {s: i for i, s in enumerate(LITERALS, 1)}
_JSON = re.compile(r'"[a-z0-9]+"|[ ]+|\n|[{}\[\]:,]')
_TAG = re.compile(r'(<node id="|</|<)(v\d+|node)("?>)')


def _tree(view):
    stack = []
    if not view.names or len(set(view.names)) != len(view.names):
        raise ValueError("A nonempty tree with unique names is required")
    for i, (depth, name) in enumerate(zip(view.levels, view.names, strict=True)):
        if name not in NAME or not 1 <= depth <= min(8, len(stack) + 1) or (i and depth == 1):
            raise ValueError("Invalid name or preorder depth")
        del stack[depth - 1 :]
        node = {"id": name, "children": []}
        if stack:
            stack[-1]["children"].append(node)
        stack.append(node)
    return stack[0]


def render(view, fmt):
    """Render the ordered KB alone, ending in exactly one LF."""
    if fmt not in FORMATS:
        raise ValueError(fmt)
    tree = _tree(view)
    if fmt == "JC":
        return json.dumps(tree, separators=(",", ":")) + "\n"
    if fmt in ("JI", "JF"):
        lines = json.dumps(tree, indent=2).splitlines()
        return "".join((line if fmt == "JI" else line.lstrip(" ")) + "\n" for line in lines)
    if fmt == "MD":
        return "".join("  " * (d - 1) + "- " + n + "\n" for d, n in zip(view.levels, view.names))
    named = fmt in ("N", "NH")

    def tags(node, d):
        pad = "  " * d if fmt in ("NH", "H") else ""
        name = node["id"]
        yield pad + (f"<{name}>" if named else f'<node id="{name}">') + "\n"
        for child in node["children"]:
            yield from tags(child, d + 1)
        yield pad + (f"</{name}>" if named else "</node>") + "\n"

    return "".join(tags(tree, 0))


def parse(body, fmt):
    """Independently read the canonical surface form into (preorder depths, names)."""
    levels, names = [], []

    def walk(node, depth):
        if depth > 8:
            raise ValueError("Tree too deep")
        levels.append(depth)
        if isinstance(node, dict):
            name, children = node["id"], node["children"]
        else:
            name, children = node.get("id", node.tag), node
        names.append(name)
        for child in children:
            walk(child, depth + 1)

    if fmt in XML:
        if "<!" in body:
            raise ValueError("Only plain tags are supported")
        walk(ET.fromstring(body), 1)
    elif fmt == "MD":
        for line in body.splitlines():
            match = re.fullmatch(r"( *)- (v[0-9]+)", line)
            if not match:
                raise ValueError("Invalid Markdown outline")
            levels.append(1 + len(match[1]) // 2)
            names.append(match[2])
    elif fmt in ("JC", "JI", "JF"):
        walk(json.loads(body), 1)
    else:
        raise ValueError(fmt)
    if render(SimpleNamespace(levels=levels, names=names), fmt) != body:
        raise ValueError("Noncanonical body")
    return tuple(levels), tuple(names)


def lex(body, fmt):
    """Scan literal text only, yielding (literal, name or None)."""
    if not body.endswith("\n") or fmt not in FORMATS:
        raise ValueError("Canonical LF-terminated body required")
    if fmt in XML or fmt == "MD":
        for line in body.splitlines():
            word = line.lstrip(" ")
            yield line[: len(line) - len(word)], None
            if fmt == "MD":
                if not word.startswith("- "):
                    raise ValueError("Missing list marker")
                yield "- ", None
                yield "ID", word[2:]
            else:
                tag = _TAG.fullmatch(word)
                if not tag:
                    raise ValueError("Unexpected XML token")
                yield tag[1], None
                yield ("node", None) if tag[2] == "node" else ("ID", tag[2])
                yield tag[3], None
            yield "\n", None
    else:
        pos = 0
        while pos < len(body):
            match = _JSON.match(body, pos)
            if not match:
                raise ValueError("Unexpected JSON token")
            word = match[0]
            pos = match.end()
            yield ("ID", word[1:-1]) if word.startswith('"v') else (word, None)


def encode(view, fmt):
    """Return unpadded x (first suffix included), isolated suffixes q, name positions."""
    slots = []
    first = {}
    for literal, name in lex(render(view, fmt), fmt):
        if name is not None:
            first.setdefault(name, len(slots))
        slots.append((TOKEN[literal], NAME[name] if name else 0))
    if len(slots) + 3 > 1024 or tuple(first) != tuple(view.names):
        raise ValueError("Context overflow or ID mismatch")
    qs = []
    for s, t in zip(view.s, view.t, strict=True):
        if not (0 <= s < len(first) and 0 <= t < len(first) and s != t):
            raise ValueError("Invalid query")
        qs.append(
            [
                (TOKEN["src="], NAME[view.names[s]]),
                (TOKEN[" dst="], NAME[view.names[t]]),
                (TOKEN[" ?\n"], 0),
            ]
        )
    return (
        np.asarray(slots + qs[0], dtype=np.int16),
        np.asarray(qs, dtype=np.int16),
        np.asarray(list(first.values()), dtype=np.int64),
    )
