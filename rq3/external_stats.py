"""Descriptive transfer estimates on whole, matched NCBI subtrees.

Each observation has three columns: point, minimum, maximum. NaN marks unknown
entries internally. Bounds cover all scheduled requests and are distinct from
the two paired bootstrap intervals, which require complete observations.
"""

from collections import Counter, defaultdict
from itertools import combinations
from os.path import commonprefix
from statistics import fmean

import numpy as np

from .analysis import DIRECTIONS, FORMATS, SUBGROUPS, _cells, _cost_range, _truth
from .models import SETTINGS
from .natural import tree_weights
from .ncbi import decode_name

QUERIES = ("0", "1", "2", "3")
VIEWS = {s.name: s.external_views() for s in SETTINGS.values() if s.external_views()}


def _index(rows):
    """One joint roster across settings, modes, names and formats."""
    cells, trees, names, questions = {}, {}, {}, {}
    ids, roots = set(), {}
    for r in rows:
        setting, view, block, fmt, q = (r[k] for k in ("setting", "view", "block", "fmt", "query"))
        if (
            r["panel"] != "ncbi"
            or view not in VIEWS.get(setting, ())
            or r["variant"] != view
            or q not in QUERIES
            or fmt not in (("prior",) if view == "prior" else FORMATS)
        ):
            raise ValueError("Unexpected NCBI condition")
        key = (setting, view, block, fmt, q)
        if key in cells or r["id"] in ids:
            raise ValueError("duplicate NCBI request")
        cells[key] = r
        ids.add(r["id"])

        root, parent, h = r["root_taxid"], r["parent_taxid"], r["h"]
        levels, labels = tuple(r["levels"]), tuple(r["names"])
        tree = (h, parent, root, r["shape"], levels)
        s, t = r["s"], r["t"]
        question = (s, t, r["answer"])
        named = "scientific" if view == "prior" else view
        if (
            roots.setdefault(root, block) != block
            or trees.setdefault(block, tree) != tree
            or h != max(levels)
            or len(levels) != len(labels)
            or parent is None
            or names.setdefault((block, named), labels) != labels
            or not 0 <= t < s < len(labels)
            or (labels[s], labels[t]) != (r["src"], r["dst"])
            or questions.setdefault((block, q), question) != question
            or r["answer"] != ("No", "Yes", "No", "Yes")[int(q)]
        ):
            raise ValueError("Inconsistent NCBI tree or paired query")
    for block in trees:
        qs = [questions[block, q] for q in QUERIES if (block, q) in questions]
        if len({s for s, _, _ in qs}) != 1 or len({t for _, t, _ in qs}) != len(qs):
            raise ValueError("Expected four distinct targets for one source")
        real, perm = (names.get((block, v)) for v in ("scientific", "permuted"))
        if real and perm and Counter(real) != Counter(perm):
            raise ValueError("Permuted names differ from the scientific name set")
    return cells, trees, names, questions


def _number(x):
    return None if np.isnan(x) else float(x)


class _Design:
    """Use identical whole-tree draws for all metrics. Batch the matrix products."""

    def __init__(self, heights, parents, seed, draws):
        self.strata = {h: np.flatnonzero(np.asarray(heights) == h) for h in sorted(set(heights))}
        self.pending = []
        self.weights = {}
        if len(heights) > len(self.strata):
            self.weights["ci95"] = tree_weights(heights, seed, draws)[:, 1:].astype(float)
        # A parent may contribute multiple trees in different height strata.
        # Resample parents globally, carry all their trees, then renormalize.
        groups, index = np.unique(parents, return_inverse=True)
        if len(groups) > 1:
            counts = tree_weights([0] * len(groups), seed + 1, draws)
            self.weights["parent_ci95"] = counts[index, 1:].astype(float)

    def effect(self, x, scale=1):
        point = x[:, 0]
        missing = int(np.isnan(point).sum())
        mean, low, high = x.sum(axis=0) / (len(x) * scale)
        out = dict(
            n=len(x),
            missing=missing,
            estimate=_number(mean),
            range=[_number(low), _number(high)],
            by_height={
                h: _number(point[idx].sum() / (len(idx) * scale)) for h, idx in self.strata.items()
            },
            ci95=None,
            parent_ci95=None,
        )
        if not missing:
            if np.all(point == point[0]):
                for key in self.weights:
                    out[key] = [out["estimate"]] * 2
            else:
                self.pending.append((out, point, scale))
        return out

    def intervals(self):
        for key, weights in self.weights.items():
            totals = weights.sum(axis=0)
            for start in range(0, len(self.pending), 128):
                results, columns, scales = zip(*self.pending[start : start + 128])
                samples = np.stack(columns) @ weights
                samples /= np.asarray(scales)[:, None] * totals
                lo, hi = np.quantile(samples, [0.025, 0.975], axis=1, overwrite_input=True)
                for item, a, b in zip(results, lo, hi, strict=True):
                    item[key] = [float(a), float(b)]


def _quartet(rows, setting):
    """Per-question costs and accuracy, four-correct J. Invalid outputs still cost tokens."""
    truth = [_truth(row) for row in rows]
    known = None not in truth
    low = sum(v == 1 for v in truth)
    high = low + truth.count(None)
    result = dict(
        J=(int(low == 4) if known else None, int(low == 4), int(high == 4)),
        accuracy=(low / 4 if known else None, low / 4, high / 4),
    )
    # Mixed-format batches: charge every attempt's wall time share once, scaled
    # by TP. A whole batch's device_seconds is repeated on each receipt.
    seconds = [
        row.get("all_attempt_seconds") if row.get("timing_complete", True) else None
        for row in rows
    ]
    result["gpu_seconds"] = (None if None in seconds else fmean(seconds) * setting.tp,) * 3
    inputs = [row.get("I") for row in rows]
    result["I"] = (None if None in inputs else fmean(inputs),) * 3
    for key in ("T", "O", "U") if setting.on else ("O", "U"):
        bounds = [_cost_range(row, key) for row in rows]
        observed = []
        for row in rows:
            value = None if row.get("missing") else row.get(key)
            if key == "U" and not row.get("missing"):
                i, o = row.get("I"), row.get("O")
                total = None if None in (i, o) else i + o
                if value is not None and total != value:
                    raise ValueError("Inconsistent NCBI token accounting")
                value = total
            observed.append(value)
        result[key] = tuple(
            None if None in values else fmean(values) for values in (observed, *zip(*bounds))
        )
    return result


def _panel(cells, blocks, setting, view):
    """Align before any contrasts, including absent queries and complete missing cells."""
    data = defaultdict(list)
    missing = absent = invalid = truncated = unknown_t = 0
    formats = ("prior",) if view == "prior" else FORMATS
    for block in blocks:
        for fmt in formats:
            rows = []
            for q in QUERIES:
                r = cells.get((setting, view, block, fmt, q))
                if r is None:
                    absent += 1
                    r = dict(missing=True)
                if _truth(r) is None:
                    missing += 1
                else:
                    invalid += bool(r.get("invalid"))
                    truncated += bool(r.get("truncated"))
                    unknown_t += SETTINGS[setting].on and r.get("T") is None
                rows.append(r)
            for key, value in _quartet(rows, SETTINGS[setting]).items():
                data[key].append(value)
    rates = dict(
        n=len(blocks) * len(formats) * 4,
        missing=missing,
        absent=absent,
        invalid=invalid,
        truncated=truncated,
        unknown_T=unknown_t,
    )
    return {
        k: np.asarray(v, dtype=float).reshape(len(blocks), len(formats), 3)
        for k, v in data.items()
    }, rates


def _minus(left, right):
    """Reverse identification endpoints for the subtrahend."""
    return left - right[..., [0, 2, 1]]


def _gap_sum(joint, pairs):
    # Combine coefficients first. A missing format appearing on both sides
    # of different directions is one unknown J, not two independent outcomes.
    coef = Counter(f for f, _ in pairs)
    coef.subtract(g for _, g in pairs)
    total = np.zeros_like(joint[:, 0])
    for i, fmt in enumerate(FORMATS):
        w = coef[fmt]
        if w:
            term = joint[:, i] * abs(w)
            total = total + term if w > 0 else _minus(total, term)
    return total


def _contrasts(data, design, *, interaction=False):
    """The same contrasts apply to levels and to within-tree differences of views."""
    effect = design.effect
    joint = data["J"]
    out = {
        key: effect(_gap_sum(joint, pairs), scale=len(pairs))
        for key, pairs in dict(P=DIRECTIONS, **SUBGROUPS).items()
    }
    for name in ("J", "accuracy"):
        out[name] = {f: effect(data[name][:, i]) for i, f in enumerate(FORMATS)}
    costs = {k: x for k, x in data.items() if k not in ("J", "accuracy")}
    out["costs"] = {
        f: {k: effect(x[:, i]) for k, x in costs.items()} for i, f in enumerate(FORMATS)
    }
    pairs, tradeoffs = {}, {}
    for f, g in DIRECTIONS:
        i, j = FORMATS.index(f), FORMATS.index(g)
        key = f + "-" + g
        pairs[key] = effect(_minus(joint[:, i], joint[:, j]))
        if not interaction:
            pairs[key]["cells"] = _cells(joint[:, i, 0], joint[:, j, 0])
        tradeoffs[key] = {k: effect(_minus(x[:, i], x[:, j])) for k, x in costs.items()}
    out.update(pairs=pairs, tradeoffs=tradeoffs)
    out["hits"] = (
        None
        if np.isnan(joint[:, :, 0]).any()
        else sum(item["estimate"] > 0 for item in pairs.values())
    )
    return out


def _rules(labels, queries):
    """Literal target-in-source and top-two LCP scores on decoded characters.

    LCP uses the known two-positive quartet balance. Average uniformly over
    ties at the cutoff, never using query positions or answers to break ties.
    """
    if not labels or len(queries) != 4:
        return [[None, 0, 1]] * 4
    names = [(decode_name(labels[s]), decode_name(labels[t])) for s, t, _ in queries]
    truth = [answer == "Yes" for _, _, answer in queries]
    substring = [t in s for s, t in names]
    lengths = [len(commonprefix((s, t))) for s, t in names]
    scores = {(i, j): lengths[i] + lengths[j] for i, j in combinations(range(4), 2)}
    best = max(scores.values())
    choices = [[q in pair for q in range(4)] for pair in scores if scores[pair] == best]

    def score(predictions):
        correct = [[a == b for a, b in zip(pred, truth, strict=True)] for pred in predictions]
        return [fmean(all(c) for c in correct), fmean(fmean(c) for c in correct)]

    return [[x] * 3 for x in score([substring]) + score(choices)]


def summarize(rows, *, seed=4000, draws=20000):
    """Use the actual tree mix, preserving each height count in the main draw.

    parent_ci95 resamples whole immediate-parent clusters. Both intervals are
    descriptive. A missing receipt leaves affected full-roster estimates null.
    Positive format gaps mean more of the indicated quantity on the left.
    """
    if draws < 1:
        raise ValueError("draws must be positive")
    cells, trees, names, questions = _index(rows)
    blocks = sorted(trees)
    heights = [trees[b][0] for b in blocks]
    parents = [trees[b][1] for b in blocks]
    settings = sorted({key[0] for key in cells})
    result = dict(
        n=len(blocks),
        by_height=dict(Counter(heights)),
        parents=len(set(parents)),
        max_trees_per_parent=max(Counter(parents).values(), default=0),
        settings={},
        lexical={},
        complete=set(settings) == set(VIEWS),
    )
    if not blocks:
        return result
    design = _Design(heights, parents, seed, draws)
    for setting in settings:
        report = result["settings"][setting] = {}
        data = {}
        for view in VIEWS[setting]:
            panel, rates = _panel(cells, blocks, setting, view)
            if rates["missing"]:
                result["complete"] = False
            if view == "prior":
                report[view] = {k: design.effect(x[:, 0]) for k, x in panel.items()}
            else:
                data[view] = panel
                report[view] = _contrasts(panel, design)
            report[view]["requests"] = rates
        for left, right in (
            ("scientific", "anonymous"),
            ("scientific", "permuted"),
            ("permuted", "anonymous"),
        ):
            if left in data and right in data:
                diff = {k: _minus(x, data[right][k]) for k, x in data[left].items()}
                report[f"{left}_minus_{right}"] = _contrasts(diff, design, interaction=True)
    for view in ("scientific", "permuted"):
        scores = np.array(
            [
                _rules(
                    names.get((b, view)), [questions[b, q] for q in QUERIES if (b, q) in questions]
                )
                for b in blocks
            ],
            dtype=float,
        )
        result["lexical"][view] = {
            rule: dict(J=design.effect(scores[:, i]), accuracy=design.effect(scores[:, i + 1]))
            for rule, i in (("substring", 0), ("lcp", 2))
        }
    design.intervals()
    return result
