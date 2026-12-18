"""Matched right-boundary twins and their left-boundary mirrors. No model calls."""

from . import trees
from .trees import NAMES


def _draw(D, rng):
    # Keys are stable node identities. No query annotations enter the rendered KB.
    children = []

    def new(kids=()):
        children.append(list(kids))
        return len(children) - 1

    def walk(roots, depth=1, mirror=False):
        for x in reversed(roots) if mirror else roots:
            yield x, depth
            yield from walk(children[x], depth + 1, mirror)

    d = rng.randint(2, D - 2)
    h = D - d
    k = rng.randint(1, h)

    def forest(size):
        roots, available = [], []
        for _ in range(size):
            parent, height = rng.choice([(None, 0)] * 2 + available)
            i = new()
            (roots if parent is None else children[parent]).append(i)
            if height + 1 < h:
                available.append((i, height + 1))
        return roots

    def chain(length):
        root = cur = new()
        for _ in range(length - 1):
            j = new()
            children[cur].append(j)
            cur = j
        return root, cur

    # M moves from T to U. Y moves from U to T. S is in M and W is in Y.
    # One further source on each side changes parent as well, so every label
    # in the 4x2 table inverts, with identical question strings.
    A, B, C = (forest(rng.randint(3, 4)) for _ in range(3))
    E, Z = forest(rng.randint(1, 3)), forest(rng.randint(0, 2))
    M, S = chain(k)
    Y0, W = chain(k)
    if k < h and rng.getrandbits(1):
        children[S].append(new())
        children[W].append(new())
    nx = rng.randint(2, 4)
    # Preserve T and U degrees separately.
    Y = [new() for _ in range(nx + len(B) + len(C))]
    second_y = rng.choice(Y)
    Y.insert(rng.randrange(len(Y) + 1), Y0)
    second_m = rng.choice(B + C)

    # X must offset Y, U and Z before S, both in total nodes and in
    # internal nodes (JSON lengths). Build disjoint paths, then attach leaves.
    yz = list(walk(Y + Z))
    count_x = len(yz) + 1
    internal_x = sum(bool(children[i]) for i, _ in yz) + 1
    if internal_x > nx * (h - 1):
        return None
    X = [new() for _ in range(nx)]
    tips, internal = [(x, 1) for x in X], []
    for _ in range(internal_x):
        parent, depth = tips.pop(rng.randrange(len(tips)))
        child = new()
        children[parent].append(child)
        internal.append(parent)
        if depth + 1 < h:
            tips.append((child, depth + 1))
    for _ in range(count_x - nx - internal_x):
        parent = rng.choice(internal)
        children[parent].insert(rng.randrange(len(children[parent]) + 1), new())

    T, U = new(), new()
    P = root = new([T, U])
    for _ in range(d - 2):
        root = new([root])

    # Reach exact height D without changing any of the forest root counts.
    common = A + B + C + E
    deepest, height = max(walk(common), key=lambda p: p[1])
    if height < h and max(k + bool(children[S]), max(dep for _, dep in walk(X))) < h:
        extra, _ = chain(h - height)
        children[deepest].append(extra)
    if len(children) > 40:
        return None
    # The scaffold is still empty below T and U. Insert unrelated structure
    # before / after the sibling pair, never between T and U.
    available = [(i, j) for i, j in walk([root]) if i not in (T, U)]
    available.extend((i, d + j) for i, j in walk(common) if d + j < D)
    while len(children) < 40:
        parent, depth = rng.choice(available)
        kids = children[parent]
        choices = [i for i in range(len(kids) + 1) if parent != P or i != kids.index(U)]
        child = new()
        kids.insert(rng.choice(choices), child)
        if depth + 1 < D:
            available.append((child, depth + 1))

    # Symmetric conditioning on legal pairs, independent of label.
    ids = [None] * 40
    ids[T], ids[U] = rng.sample(NAMES, 2)
    pool = [
        x
        for x in NAMES
        if x not in (ids[T], ids[U])
        and trees.train_allowed(x, ids[T])
        and trees.train_allowed(x, ids[U])
    ]
    sources = (S, W, second_m, second_y)
    for i, name in zip(sources, rng.sample(pool, 4)):
        ids[i] = name
    remaining = [x for x in NAMES if x not in ids]
    for i, name in zip([x for x in range(40) if ids[x] is None], rng.sample(remaining, 34)):
        ids[i] = name

    rows = []
    for mirror in (False, True):
        for flip in (False, True):
            if flip:
                children[T], children[U] = A + Y, Z + B + [M] + C + X + E
            else:
                children[T], children[U] = A + X + B + [M] + C, Z + Y + E
            keys, levels = zip(*walk([root], mirror=mirror))
            pos = {node: i for i, node in enumerate(keys)}
            src = tuple(pos[i] for i in sources for _ in range(2))
            dst = (pos[T], pos[U]) * 4
            labels = tuple(int((i in (0, 3, 4, 7)) != flip) for i in range(8))
            rows.append(
                dict(levels=levels, names=tuple(ids[i] for i in keys), s=src, t=dst, y=labels)
            )
    return rows


def generate(height, rng, excluded):
    if height not in trees.HEIGHTS:
        raise ValueError("height outside 4..8")
    for _ in range(10_000):
        rows = _draw(height, rng)
        if rows is None:
            continue
        keys = {trees.shape_key(r["levels"]) for r in rows[:2]}
        if len(keys) == 2 and not keys.intersection(excluded):
            return rows
    raise RuntimeError(f"failed to construct matched twins at height {height}")
