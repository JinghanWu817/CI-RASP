"""Offline negative controls on serialized text. Predictions never enter model inputs."""

from collections import Counter, defaultdict
from functools import lru_cache
from types import SimpleNamespace
import re
from ci_rasp.formats import render


def template64(is_open, short=True):
    if short:
        # Three disjoint, pre-addressed width-5 EVENT windows: [11,15], [27,31], [43,47].
        bits = {k: is_open(k) for start in (11, 27, 43) for k in range(start, start + 5)}
        # Signed indices +i denote O_i and -i denote C_i.
        clauses = [
            (29, -13, 45, -15),
            (27, 28, 13, -46),
            (-29, -27, 28, 45),
            (-29, 27, -28, 45),
            (-45, -28, 13),
            (47, -29, 13, 31),
            (29, 13, -47),
            (45, 27, 28, 29, -14),
        ]
        return any(all(bits[abs(i)] == (i > 0) for i in term) for term in clauses)
    # A second, more readable rule, making at most seven binary probes.
    if not is_open(2):
        return is_open(19) and is_open(45)
    if not is_open(22):
        return is_open(13) and is_open(39)
    if not is_open(5):
        return is_open(9) and is_open(27) and is_open(45)
    if is_open(10):
        return is_open(13) and is_open(31) and is_open(47)
    return is_open(13) and is_open(29) and is_open(43)


def event_rule(body, src, dst, short=True):
    """Input is the raw anonymous A body (or JSON equivalent) and its two queried names.
    Only endpoint coordinates, event count and binary opening/closing tags are used.
    Never reads p, d, r, template class, labels or the opposite branch.
    """
    if body.startswith("<"):
        lines = body.splitlines()
        a = lines.index(f'<node id="{dst}">')
        b = lines.index(f'<node id="{src}">')
        is_open = lambda k: lines[a + k][1] != "/"
        size = len(lines)
    else:
        # One brace event per JSON object boundary. Each id immediately follows its opening brace.
        tags = list(re.finditer(r"[{}]", body))
        slots = {
            m[1]: i for i, m in enumerate(re.finditer(r'\{\s*"id"\s*:\s*"(v\d+)"|\}', body)) if m[1]
        }
        a, b = slots[dst], slots[src]
        is_open = lambda k: tags[a + k][0] == "{"
        size = len(tags)
    delta = b - a
    if size == 80:
        return (0 < delta < 29) if delta not in (29, 30, 31) else is_open(19) and is_open(21)
    assert size == 128
    if delta not in (57, 58, 59):
        return 0 < delta < 57
    return template64(is_open, short)


def tier_rule(events, panel):
    """Legacy controls. Offset zero is the opening of P."""
    if panel == "four":
        return int(events[5] == "O")
    u = 3 if events[2] == "C" else 23
    return 3 + int(events[u + 2] == "C") + int(events[u + 5] == "C")


def _best(bits, labels, depth):
    """Empirical oracle for <= depth adaptive open/close probes, class-balanced.

    Optimizes *on* the supplied layouts. An upper envelope for this finite set
    of features, not an estimate of out-of-layout prediction accuracy.
    """
    n = len(bits)
    mask = (1 << n) - 1
    cols = [sum((int(c == "O") << i) for i, c in enumerate(col)) for col in zip(*bits, strict=True)]
    cols = sorted({min(x, mask ^ x) for x in cols} - {0})
    classes = [sum(int(v == k) << i for i, v in enumerate(labels)) for k in sorted(set(labels))]
    groups = len(classes)
    weights = [1 / (groups * c.bit_count()) for c in classes]

    @lru_cache(None)
    def best(sub, k):
        score = max((sub & c).bit_count() * w for c, w in zip(classes, weights))
        if k == 0 or any((sub & c) == sub for c in classes):
            return score
        for x in cols:
            left = sub & x
            if left and left != sub:
                score = max(score, best(left, k - 1) + best(sub ^ left, k - 1))
        return score

    result = [best(mask, k) for k in range(depth + 1)]
    best.cache_clear()
    return result


def check(rows):
    """Run both historic rules on actual renderings, one copy per format and query."""
    totals = defaultdict(list)
    tier = defaultdict(list)
    examples = defaultdict(list)
    paired = Counter()
    for r in rows:
        panel, fmt, kind = r["panel"], r["fmt"], r["kind"]
        if panel == "paired" and fmt == "A" and kind in ("target", "source"):
            anchor = "positive" if r["answer"] == "No" else "negative"
            paired[anchor + ("/target_first" if r["t"] < r["s"] else "/source_first")] += 1
        if panel not in ("four", "six", "challenge") or fmt not in ("A", "JC", "JF"):
            continue
        body = render(SimpleNamespace(**r), fmt)
        truth = r["answer"] == "Yes"
        for method in ("fixed", "adaptive"):
            pred = event_rule(body, r["src"], r["dst"], method == "fixed")
            for subset in ("all", "anchors") if kind == "anchor" else ("all",):
                totals[panel, fmt, method, subset].append((r["block"], truth, pred))
        if fmt == "A" and kind in ("anchor", "challenge"):
            lines = body.splitlines()
            target = lines.index(f'<node id="{r["dst"]}">')
            events = "".join("C" if line.startswith("</") else "O" for line in lines)
            # Cut before the source in the shortest main anchor case.
            span = 28 if panel == "four" else 55
            z = events[target : target + span + 1]
            if len(z) != span + 1:
                raise ValueError("Short anonymous probe")
            label = int(r["inside"]) if panel == "four" else r["d"]
            # Six-tree d is shared across both sides. The legacy attack ignores the query.
            pred = tier_rule(events[2:] if panel == "six" else z, panel)
            tier[panel].append((label, pred))
            examples[panel].append((z[1:], truth, label))
    answers = {}
    for key, v in totals.items():
        hit = sum(y == p for _, y, p in v)
        rates = [
            sum(y == p == c for _, y, p in v) / sum(y == c for _, y, p in v) for c in (True, False)
        ]
        blocks = {b for b, _, _ in v}
        answers["/".join(key)] = dict(
            n=len(v),
            correct=hit,
            accuracy=hit / len(v),
            balanced=sum(rates) / 2,
            blocks=len(blocks),
            all_correct=len(blocks - {b for b, y, p in v if y != p}),
        )
    levels = {}
    for k, v in tier.items():
        y, p = zip(*v)
        levels[k] = dict(
            n=len(v),
            hits=sum(a == b for a, b in v),
            accuracy=sum(a == b for a, b in v) / len(v),
            mean_prediction={
                str(a): sum(b for c, b in v if c == a) / y.count(a) for a in sorted(set(y))
            },
        )
        m = levels[k]["mean_prediction"]
        levels[k]["old_cost_contrast"] = m[str(max(y))] - m[str(min(y))]
        levels[k]["best_relabel"] = sum(
            max(Counter(a for a, b in v if b == c).values()) for c in set(p)
        ) / len(v)
    oracle = {}
    for k, v in examples.items():
        bits, y, d = zip(*v)
        # The sign of a response to a single bit can be arbitrary. Report
        # the largest absolute change even when the tier accuracy is low.
        low, high = min(d), max(d)
        gap = [
            sum((z == "O") * ((t == high) - (t == low)) for t, z in zip(d, col)) / d.count(high)
            for col in zip(*bits, strict=True)
        ]
        oracle[k] = dict(
            answer=_best(bits, y, 3),
            tier=_best(bits, d, 3),
            width=len(bits[0]),
            max_bit_gap=max(map(abs, gap)),
            max_bit_at=1 + max(range(len(gap)), key=lambda i: abs(gap[i])),
        )
    return dict(answers=answers, tiers=levels, adaptive_oracle=oracle, paired=paired)
