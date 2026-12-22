"""Query-independent symbolic trees for the RQ3 counterfactual panels.

All coordinates here are zero-based preorder slots. Names are assigned only after
a whole skeleton (including any diagnostic variants) passes the exclusion check.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations_with_replacement, product
from random import Random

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
    if len(levels) not in (40, 64) or levels[0] != 1 or not 4 <= max(levels) <= 8:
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


def closes(levels):
    """Number of consecutive closes after each opening, including the final run."""
    return tuple(a - b + 1 for a, b in zip(levels, (*levels[1:], 1)))


def _shift(levels, offset):
    return tuple(x + offset for x in levels)


def _flatten(forest, depth):
    return tuple(d + depth - 1 for tree in forest for d in tree)


@cache
def _forests(n, limit):
    """One representative of each unordered forest with subtrees of size ≤ limit."""
    if not n:
        return ((),)
    result = []
    for size in range(1, min(n, limit) + 1):
        for children in _forests(size - 1, limit):
            first = (1,) + _flatten(children, 2)
            for rest in _forests(n - size, limit):
                if not rest or first <= rest[0]:
                    result.append((first,) + rest)
    return tuple(result)


def _tails(r, spare=2, depth=4):
    # The r-node chain ends at s. Put spare nodes before a chain child at any level.
    if r == 0:
        if not spare:
            yield ()
        return
    for n in range(spare + 1):
        for forest in _forests(n, 2):
            for rest in _tails(r - 1, spare - n, depth + 1):
                yield _flatten(forest, depth) + (depth,) + rest


def four_pool(r):
    padding = 8 - 2 * r
    return [
        (tail, _flatten(at_f, 3) + _flatten(at_root, 2))
        for n in range(padding + 1)
        for at_f, at_root, tail in product(
            _forests(n, 3), _forests(padding - n, 3), tuple(_tails(r))
        )
    ]


def six_pool():
    # A mirrored pair can differ only in sibling order. Never treat a swapped
    # filling pair as an extra independent candidate.
    return list(combinations_with_replacement(_forests(5, 5), 2))


def challenge_pool():
    return list(_forests(5, 5))


_CHAIN = (1, 2)


def x_eligible(pair):
    return any(_CHAIN in forest for forest in pair)


def orient(pair, side, rng):
    """Random orientation. The selected X side needs a two-node chain first."""
    choices = [
        (a, b) for a, b in (pair, pair[::-1]) if not side or _CHAIN in (a if side == "L" else b)
    ]
    if not choices:
        raise ValueError("selected side lacks an X chain")
    left, right = rng.choice(choices)

    def arrange(forest, selected):
        trees = list(forest)
        if selected:
            trees.remove(_CHAIN)
        rng.shuffle(trees)
        return ((4, 5) if selected else ()) + _flatten(trees, 4)

    return arrange(left, side == "L"), arrange(right, side == "R")


# Relative depth words in the specified leaf order. The same U,V,G shapes
# recur across all depths even though their siblings are visited differently.
_SLOT = {"L": (1, 2, 3, 4, 3, 4, 3, 4, 2), "B": (1, 2, 3, 4, 5, 2, 3, 3, 3)}
_U = {
    3: (1, 2, 3, 3, 4, 4, 5, 2),
    4: (1, 2, 2, 3, 4, 4, 5, 3),
    5: (1, 2, 2, 3, 3, 4, 5, 4),
}
_V = {3: (1, 2, 3, 4, 4, 5, 3), 4: (1, 2, 3, 3, 4, 5, 4), 5: (1, 2, 3, 3, 4, 4, 5)}
_G = {"15": (1, 2, 3, 3, 4, 5), "33": (1, 2, 3, 4, 5, 3)}
_ONLY_A = ("A",)


# Both shallow words and all twenty deep words with the original exact
# (size, outdegrees, total depth, internal depth) signature.
_FOUR_SLOTS = {
    "L": ("122343434", "123434342"),
    "B": (
        "122323445",
        "122323454",
        "122344523",
        "122345423",
        "123223445",
        "123223454",
        "123233345",
        "123233453",
        "123234452",
        "123234533",
        "123234542",
        "123332345",
        "123334523",
        "123345323",
        "123445223",
        "123445232",
        "123452333",
        "123453323",
        "123454223",
        "123454232",
    ),
}


def _four_module(slot, tail, positive, offset, *, before=(4,), words=_SLOT, leaf=False):
    # X follows E. Rehanging E closes P before E, then gives E the
    # remaining siblings. X and V keep the same event coordinates.
    if offset:
        before = (3,) + (4,) * (len(before) - 1)
    v = 4 if positive else 3
    # In a negative example the suffix is attached under V at depth three.
    v_block = (v,) if len(before) == 4 else (v, 4 if leaf else v + 1)
    return (3,) + before + _shift(words[slot], 3) + v_block + tail


def _four_layout(tail, r, layout, diagnostic):
    rank = tuple(_tails(r)).index(tail)
    # Use the original spare-node rank injectively within each layout family.
    # A diagnostic block always reserves E for the offset intervention.
    n = (1, 2, 3, 4)[layout % 4] if diagnostic else (1, 2, 0, 3, 4)[layout % 5]
    if n == 0:
        fillers = (((), (4,) + tail),) * 2
    elif n == 1:
        fillers = (((4,), tail),) * 2
    elif n == 2:
        compact = tuple(_tails(r, 1))
        a, b = divmod(rank, len(compact))
        if a == len(compact):
            fillers = (((4, 4), compact[0]),) * 2
        else:
            fillers = (((4, 4), compact[a]), ((4, 5), compact[b]))
    else:
        forests = tuple(combinations_with_replacement(_forests(n, 3), 2))[rank]
        fillers = tuple((_flatten(f, 4), tuple(range(4, 4 + r))) for f in forests)
    deep = _FOUR_SLOTS["B"][(7 * layout + rank) % 20]
    # The event at offset 5 must not by itself mark the deep side.
    shallow_words = _FOUR_SLOTS["L"]
    if n == 0:
        word = "".join("O" + "C" * k for k in closes(tuple(map(int, deep))))
        close_at_five = word[4] == "C"
        shallow = shallow_words[int(close_at_five)]
    elif n == 1:
        shallow = shallow_words[int(deep[2] == "3")]
    else:
        shallow = shallow_words[(layout // 2 + rank) % 2]
    return fillers, {k: tuple(map(int, w)) for k, w in (("B", deep), ("L", shallow))}


def _r_tail(r):
    return (4,) * (3 - r) + tuple(range(4, 4 + r))


# See LAYOUTS.md. The values 1 and 11 label position strata, not coordinates.
# Cycle a separate deterministic counter inside each placement / diagnostic cell.
# Early and late versions of one block always differ by ten preorder slots.
_SIX_LAYOUTS = (
    (),
    (4,),
    (4, 4),
    (4, 5),
    (4, 5),
    (4, 4),
    (),
    (4,),
    (4, 4),
    (4, 5),
    (),
    (4,),
    (4, 4),
    (4, 5),
)


def _filling(q, p, g, layout):
    small = _SIX_LAYOUTS[layout % len(_SIX_LAYOUTS)]
    branch = _shift(_G[g], 3)
    # Keep a complete X chain at the start of Q in every selected layout.
    n = len(small)
    if p == 1:
        before = small
        after = branch + q[: min(5, 6 - n)] + (4,) * (not n)
        x_at = 1 + n + 15 + 6
    elif p == 11:
        if n == 0:
            before = branch + q[:4]
            after = (4, 4)
            x_at = 7
        else:
            before = (4,) * n + q[:4] + branch
            after = (4,) * (2 - n)
            x_at = 1 + n
    else:
        raise ValueError("unknown position stratum")
    return before, after, x_at


def _six_module(q, r, p, d, g, positive, rehang=False, *, layout=0):
    if rehang:
        if q[:2] != (4, 5) or not positive:
            raise ValueError("X intervention needs a positive module with X(x)")
        q = (3, 4) + q[2:]
    before, after, _ = _filling(q, p, g, layout)
    u = _shift(_U[d], 3)
    v = _shift(_V[d], 3 if positive else 2)
    return (3,) + before + u + v + after + _r_tail(r)


def _mirror(
    kind, modules, pos, r, *, placement="", d=0, p=0, g="", padding=(), balance=False, coords
):
    """Two anchors, optionally completed to the six-query checkerboard."""
    width = len(modules[0])
    if len(modules[1]) != width or width != (31 if d else 15 + r):
        raise ValueError("incorrect module size")
    h = (1, 2) + modules[0] + modules[1] + padding
    if max(h) != (7 if placement == "LL" else 8):
        raise ValueError("incorrect peak depth")
    start = {"L": 2, "R": 2 + width}
    src = {side: i + width - 1 for side, i in start.items()}
    formats = FORMATS if kind in ("anchor", "BB", "swap_g") else _ONLY_A
    questions = []
    for side in "LR":
        if kind in ("offset", "x") and side != pos:
            continue
        yes = (side == pos or pos == "both") and kind not in ("offset", "x")
        questions.append(Question(side, kind, src[side], start[side], yes, formats, side))
        if pos == "both":
            other = "R" if side == "L" else "L"
            questions.append(
                Question(side + other, "cross", src[side], start[other], False, _ONLY_A, side)
            )
    if balance:
        neg = "R" if pos == "L" else "L"
        i = start[neg]
        v = i + coords["v_at"]
        w = h.index(3 + r, i + coords["u_at" if d else "x_at"], v)
        for s, t, yes, side in (
            (w, i, True, neg),
            (w, start[pos], False, neg),
            (src[neg], v, True, neg),
            (src[pos], v, False, pos),
        ):
            questions.append(Question(f"{s}-{t}", "balance", s, t, yes, _ONLY_A, side))
    meta = dict(width=width, pos=pos, placement=placement, p=p, d=d, g=g, **coords)
    variant = f"{kind}-{placement or d}-{pos}"
    return Tree(variant, h, tuple(questions), meta)


def four(r, candidate, side="", *, layout=0):
    tail, padding = candidate
    fillers, words = _four_layout(tail, r, layout, bool(side))
    n = len(fillers[0][0])
    coords = dict(x_at=1 + n, v_at=10 + n, offset_at=19 + 2 * n, layout=layout)

    def make(kind, placement, pos):
        modules = [
            _four_module(
                slot,
                suffix,
                pos in (s, "both"),
                kind == "offset" and s == pos,
                before=e,
                words=words,
                leaf=n > 0 and (layout // 3) % 2,
            )
            for s, slot, (e, suffix) in zip("LR", placement, fillers)
        ]
        return _mirror(
            kind,
            modules,
            pos,
            r,
            placement=placement,
            padding=padding,
            balance=bool(side) and kind == "anchor",
            coords=coords,
        )

    for placement in ("BL", "LB"):
        for pos in "LR":
            yield make("anchor", placement, pos)
        if side:
            yield make("double", placement, "both")
            yield make("offset", placement, side)
    if side:
        for placement, pos in product(("LL", "BB"), "LR"):
            yield make(placement, placement, pos)


def _check_witness(a, b, d, pairs):
    """The only changed close runs must be the designated k versus k+1 pairs."""
    ca, cb = closes(a), closes(b)
    changed = {i for i, (x, y) in enumerate(zip(ca, cb, strict=True)) if x != y}
    if changed != {i for pair in pairs for i in pair}:
        raise ValueError("unexpected change to a close run")
    for i, j in pairs:
        if (ca[i], ca[j], cb[i], cb[j]) != (d - 1, d, d, d - 1):
            raise ValueError("invalid truncated-run witness")


def six(r, candidate, p, side="", *, layout=0):
    def make(kind, d, pos):
        actual = 12 - p if kind == "alt_p" else p
        g = "33" if (d == 5) != (kind == "swap_g") else "15"
        before, _, x_at = _filling(candidate[0], actual, g, layout)
        n = len(before)
        modules = [
            _six_module(
                q, r, actual, d, g, pos in (s, "both"), kind == "x" and s == pos, layout=layout
            )
            for s, q in zip("LR", candidate)
        ]
        return _mirror(
            kind,
            modules,
            pos,
            r,
            d=d,
            p=actual,
            g=g,
            coords=dict(layout=layout, prefix=n, u_at=n + 1, v_at=n + 9, x_at=x_at),
            balance=bool(side) and kind == "anchor",
        )

    histograms = set()
    for d in (3, 4, 5):
        kinds = ["anchor"]
        if side:
            kinds += ["alt_p"]
            if d != 4:
                kinds += ["swap_g"]
        for kind in kinds:
            left, right = (make(kind, d, s) for s in "LR")
            i = 2 + 8 + left.meta["prefix"]
            _check_witness(left.levels, right.levels, d, [(i, i + 7), (i + 38, i + 31)])
            if kind == "anchor":
                for tree in (left, right):
                    histograms.add(tuple(sorted(Counter(closes(tree.levels)).items())))
            yield left
            yield right
        if side:
            yield make("double", d, "both")
            yield make("x", d, side)
    if len(histograms) != 1:
        raise ValueError("six-tree close-run histograms differ")


# A reserved witness in each challenge reaches height eight. At d=5
# each of the other two V chains already reaches that height.
_PEAK = {3: (4, 5, 6, 7, 8, 5), 4: (4, 5, 6, 7, 8, 6)}


# Nodes transferred from the *end* of the fixed opposite module. None of
# the inserted forests split a witness pair or narrow the three gaps.
_GAPS = (
    ((4,), (), ()),
    ((4, 4), (), ()),
    ((4, 4, 4), (), ()),
    ((4, 4, 5), (), ()),
    ((4,), (4,), ()),
    ((4,), (), (4,)),
    ((4, 4), (4,), ()),
    ((4, 4), (), (4,)),
    ((4,), (4,), (4,)),
    ((4,), (4, 5), ()),
    ((4,), (), (4, 5)),
    ((4, 4, 4), (), ()),
)


@cache
def _options(d, size):
    """Rooted preorder words whose last close run is d-1."""

    def visit(h):
        if len(h) == size:
            if h[-1] == d + 2:
                yield h
            return
        for x in range(5, min(h[-1] + 2, 9)):
            yield from visit((*h, x))

    return tuple(visit((4,)))


def _probes(d, layout, r):
    if d == 5:
        return ((4, 5, 6, 7),) * 3, 0
    # Fixed layout table indexed by (r, layout), independent of names and labels.
    rng = Random(100 * r + layout)
    # Reserve one six-node witness reaching height 8, and distribute the
    # remaining nodes among two other witnesses and the intervening gaps.
    peak = rng.randrange(3)
    spare = 27 - 3 * d - 12
    us = []
    for k in range(3):
        if k == peak:
            us.append(_PEAK[d])
            continue
        first = k == 0 and len(_GAPS[layout][0]) <= 2
        size = rng.randint(5 if first else 3, min(8, 3 + spare))
        opts = _options(d, size)
        if first:
            # Hold the historic two tier probes fixed across d.
            opts = [h for h in opts if h[:4] == (4, 5, 6, 7) and h[4] != 7]
        us.append(rng.choice(opts))
        spare -= size - 3
    return us, spare


def challenge(r, candidate, side, *, layout=0):
    gaps = _GAPS[layout % len(_GAPS)]
    extra = sum(map(len, gaps))
    other = (
        (3,)
        + _shift(_G["15"], 3)
        + _flatten(candidate, 4)
        + _shift(_U[3], 3)
        + _shift(_V[3], 3)
        + (4,)
        + _r_tail(r)[: 3 - extra]
    )
    width = 31 + extra
    left_width = width if side == "L" else len(other)
    start = 2 if side == "L" else 2 + left_width
    for d in (3, 4, 5):
        us, spare = _probes(d, layout % len(_GAPS), r)
        x = layout % (spare + 1)
        y = (layout // 2) % (spare - x + 1)
        inserts = (0, x, y)
        spare -= x + y
        positive = None
        for site in range(4):
            module, pairs = (3,), []
            for j, u in enumerate(us, 1):
                module += gaps[j - 1] + (4,) * inserts[j - 1]
                i = len(module) + len(u) - 1
                pairs.append((i, i + d))
                module += u + _shift(tuple(range(d)), 3 if site == j else 4)
            module += (4,) * spare + _r_tail(r)
            if len(module) != width or max(module) != 8:
                raise ValueError("invalid challenge side")
            if site == 0:
                positive = module
            else:
                _check_witness(positive, module, d, [pairs[site - 1]])
            h = (1, 2) + (module + other if side == "L" else other + module)
            q = Question(side, "challenge", start + width - 1, start, not site, _ONLY_A, side)
            meta = dict(
                width=width,
                left_width=left_width,
                other_width=len(other),
                d=d,
                site=site,
                layout=layout,
                gaps=tuple(len(g) + n for g, n in zip(gaps, inserts)),
                probe_sizes=tuple(map(len, us)),
            )
            yield Tree(f"d{d}-site{site}", h, (q,), meta)
