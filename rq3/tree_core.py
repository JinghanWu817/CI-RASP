"""Preorder paths and canonical subtree identifiers for B1."""

from dataclasses import dataclass
import hashlib

from ci_rasp.formats import FORMATS


@dataclass(frozen=True)
class Question:
    query: str
    kind: str
    s: int
    t: int
    yes: bool
    formats: tuple = FORMATS
    side: str = ""


@dataclass(frozen=True)
class Tree:
    variant: str
    levels: tuple
    questions: tuple
    meta: dict


def paths(levels):
    """Validate the depth word and return the path to each node, inclusive."""
    if not 35 <= len(levels) <= 45 or levels[0] != 1 or not 4 <= max(levels) <= 8:
        raise ValueError("invalid tree size, root or height")
    stack, result = [], []
    for i, depth in enumerate(levels):
        if type(depth) is not int or not (1 + bool(i) <= depth <= len(stack) + 1):
            raise ValueError(f"invalid depth at preorder slot {i}")
        stack[depth - 1 :] = [i]
        result.append(tuple(stack))
    return result


def shape_key(levels):
    """Unordered recursive bracket code, byte-for-byte RQ2 compatible at n=40."""
    ancestors = paths(levels)
    codes = [[] for _ in levels]
    for i in reversed(range(len(levels))):
        code = "1" + "".join(sorted(codes[i], reverse=True)) + "0"
        if i:
            codes[ancestors[i][-2]].append(code)
    return f"{int(code, 2):0{len(levels) // 2}x}"


def excluded_shape(code, excluded):
    """Raw keys identify current-run duplicates. History is published as hashes only."""
    return code in excluded or hashlib.sha256(code.encode("ascii")).hexdigest() in excluded
