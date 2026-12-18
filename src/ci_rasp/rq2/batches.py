"""Epoch-local sampling and packed tables for the four-layer and depth studies."""

from hashlib import sha256
from typing import NamedTuple

import numpy as np
import torch

from ..formats import FORMATS, encode
from ..policy import child_seed
from .network import CONTEXT, LITERALS, NAMES


def seed_for(seed, tag, epoch=0):
    """The decoder uses the block seed directly. All formats share these children."""
    role = {"order": 0, "warm": 1, "joint": 2}[tag]
    return child_seed(seed, role, epoch)


def epoch_plan(seed, epoch, size, warm):
    """Stage 1 returns [step,slot,query], with flattened view/question indices.

    For 8k views, batch diversity is 64 distinct trees per update. Short fixtures
    use an ordinary independent shuffle of all question indices per slot.
    Stage 2 returns [step,slot] view indices, each with all eight questions.
    """
    tag = "warm" if warm else "joint"
    rng = np.random.Generator(np.random.PCG64(seed_for(seed, tag, epoch)))
    if not warm:
        return np.column_stack([rng.permutation(size) for _ in range(8)])
    if size < 64 or size % 8:
        return np.stack([rng.permutation(size * 8).reshape(size, 8) for _ in range(8)], axis=1)
    cols = rng.random((8, size, 8)).argsort(axis=-1)
    plan = np.empty((size, 8, 8), dtype=np.int64)
    for j, part in enumerate(np.split(plan, 8)):
        deck = rng.permutation(size).reshape(-1, 8)
        shifts = rng.choice(len(deck), 8, replace=False)
        ids = np.stack([np.roll(deck, shift, axis=0) for shift in shifts], axis=1)
        ids = ids[rng.permutation(len(deck))]
        part[:] = 8 * ids + cols[np.arange(8)[None, :, None], ids, j]
    return plan


class Batch(NamedTuple):
    x: torch.Tensor
    q: torch.Tensor
    length: torch.Tensor
    pos: torch.Tensor
    st: torch.Tensor
    y: torch.Tensor
    unused_embeddings: tuple[torch.Tensor, ...] = ()


def _columns(views):
    st = np.stack((np.array([v.s for v in views]), np.array([v.t for v in views])), -1)
    y = np.array([v.y for v in views])
    if (
        st.shape != (*y.shape, 2)
        or len(y.shape) != 2
        or y.shape[1] not in (4, 8)
        or st.min() < 0
        or st.max() >= 40
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid source, target or truth table")
    return st, y


def _check_joint(st, y):
    # Source left of target, inside its subtree, or right of the subtree.
    order = np.where(st[..., 0] < st[..., 1], 0, np.where(y, 1, 2))
    if (
        y.shape[1] != 8
        or not np.array_equal(order == 1, y)
        or any(not np.all((order == i).sum(1) == n) for i, n in enumerate((2, 4, 2)))
    ):
        raise ValueError("Each training view must have 2/4/2 before/inside/after labels")


class Bank:
    """Store byte-valued token and name channels once per KB, independent of query."""

    def __init__(self, views, formats, device, alternate=None):
        if (
            not views
            or not formats
            or len(set(formats)) != len(formats)
            or not set(formats) <= set(FORMATS)
        ):
            raise ValueError("Empty data or invalid formats")
        self.formats, self.size = tuple(formats), len(views)
        self.device = device
        n = self.size
        st, y = _columns(views)
        names = np.array([[int(a[1:]) + 1 for a in v.names] for v in views])
        if names.shape != (n, 40) or names.min() < 1 or names.max() >= NAMES:
            raise ValueError("Expected 40 nodes from the fixed name pool")
        if alternate is not None:
            if len(alternate) != n or any(
                a.names != b.names or a.levels != b.levels for a, b in zip(views, alternate)
            ):
                raise ValueError("Alternate queries must preserve the same tree and names")
            extra, labels = _columns(alternate)
            st, y = np.concatenate((st, extra)), np.concatenate((y, labels))
            _check_joint(st, y)
        self.st = torch.as_tensor(st, dtype=torch.long, device=device)
        self.y = torch.as_tensor(y, dtype=torch.long, device=device)
        channels = names[np.arange(len(st))[:, None, None] % n, st]
        queries = np.zeros((*y.shape, 3, 2), dtype=np.uint8)
        queries[..., :2, 1] = channels
        length = np.empty((len(formats), n), dtype=np.int64)
        pos = np.empty((len(formats), n, 40), dtype=np.int64)
        toks = np.zeros((len(formats), n, CONTEXT, 2), dtype=np.uint8)
        # All suffixes use the same three literals and names drawn from the KB.
        # Track vocabulary support across the whole bank, independent of batches.
        absent_literals = np.ones(LITERALS, dtype=bool)
        absent_names = np.ones(NAMES, dtype=bool)
        absent_names[names] = False
        for f, fmt in enumerate(formats):
            for i, view in enumerate(views):
                x, q, p = encode(view, fmt)
                if f == 0 and i == 0:
                    queries[..., 0] = q[0, :, 0]
                if (
                    len(x) > CONTEXT
                    or np.min(x) < 0
                    or np.max(x[:, 0]) >= LITERALS
                    or np.max(x[:, 1]) >= NAMES
                    or not np.array_equal(x[-3:], q[0])
                    or not np.array_equal(q, queries[i])
                    or np.min(p) < 0
                    or np.max(p) >= len(x) - 3
                    or not np.array_equal(x[p, 1], names[i])
                ):
                    raise ValueError(f"Unexpected encoding for {fmt} view {i}")
                length[f, i] = len(x)
                pos[f, i] = p
                toks[f, i, : len(x)] = x
                absent_literals[x[:, 0]] = False
        self.unused_embeddings = tuple(
            torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=device)
            for mask in (absent_literals, absent_names)
        )
        self.widths = length.max(axis=1).tolist()
        self.x = torch.as_tensor(toks[:, :, : max(self.widths)].copy(), device=device).flatten(
            0, 1
        )
        self.length = torch.as_tensor(length, device=device).flatten()
        self.pos = torch.as_tensor(pos, device=device).flatten(0, 1)
        self.q = torch.as_tensor(queries, device=device)
        self.offsets = torch.arange(8, device=device) * (n if len(formats) == 8 else 0)
        self.cached = None

    def batches(self, step, seed, warm, microbatch):
        n = self.size
        epoch, within = divmod(step - 1, n)
        key = (seed, epoch, warm)
        if self.cached != key:
            order = epoch_plan(seed, epoch, n, warm)
            self.digest = sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
            self.order = torch.as_tensor(order, device=self.device)
            self.cached = key
        plan = self.order[within]
        if warm:
            ids, col = plan.flatten() // 8, plan.flatten() % 8
            rows = ids + self.offsets.repeat_interleave(8)
            # Use uniform padding across logical slots to preserve reduction order.
            for i in range(0, 64, microbatch):
                sl = slice(i, i + microbatch)
                r, c, v = rows[sl], col[sl], ids[sl]
                yield Batch(
                    self.x[r],
                    self.q[v, c],
                    self.length[r],
                    self.pos[r],
                    self.st[v, c],
                    self.y[v, c],
                    self.unused_embeddings,
                )
        else:
            rows = plan + self.offsets
            ids = plan + (epoch % 2) * n
            for i in range(0, 8, microbatch // 8):
                sl = slice(i, i + microbatch // 8)
                r, v = rows[sl], ids[sl]
                yield Batch(
                    self.x[r], self.q[v], self.length[r], self.pos[r], self.st[v], self.y[v]
                )

    def panel(self, index, size):
        for start in range(0, min(size, self.size), 32):
            stop = min(start + 32, size, self.size)
            off = self.size * index
            yield Batch(
                self.x[off + start : off + stop, : self.widths[index]],
                self.q[start:stop],
                self.length[off + start : off + stop],
                self.pos[off + start : off + stop],
                self.st[start:stop],
                self.y[start:stop],
            )
