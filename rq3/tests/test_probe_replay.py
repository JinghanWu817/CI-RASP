"""Exact scope of the old 13,608-item attack, including calibration fixtures."""

from collections import Counter, defaultdict
from types import SimpleNamespace

from ci_rasp.formats import render
from rq3 import appendix_panels as panels
from rq3.probes import event_rule


def replay():
    totals = defaultdict(Counter)
    natural = defaultdict(list)
    for seed in range(902201, 902213):
        used = set()
        for cal in (True, False):
            for r in panels.generate(seed, cal, used, small=True):
                panel, fmt = r["panel"], r["fmt"]
                if fmt not in ("A", "JC", "JF") or panel in ("extra", "paired"):
                    continue
                body = render(SimpleNamespace(**r), fmt)
                y = r["answer"] == "Yes"
                if panel == "natural":
                    if fmt == "A":
                        natural[seed, cal, r["block"]].append(
                            event_rule(body, r["src"], r["dst"]) == y
                        )
                    continue
                for short, rule in ((True, "fixed"), (False, "adaptive")):
                    correct = event_rule(body, r["src"], r["dst"], short) == y
                    totals[rule][panel, fmt, correct] += 1
    return {
        "natural": dict(all_correct=sum(map(all, natural.values())), n=len(natural)),
        "attacks": {
            rule: dict(
                n=sum(counter.values()),
                hits=sum(n for (_, _, hit), n in counter.items() if hit),
                by_panel={
                    f"{p}/{f}": dict(
                        n=counter[p, f, True] + counter[p, f, False], hits=counter[p, f, True]
                    )
                    for p, f, _ in sorted(counter)
                },
            )
            for rule, counter in totals.items()
        },
    }


def test_legacy_13608_response_attack():
    data = replay()
    assert data["natural"] == dict(all_correct=0, n=120)
    for attack in data["attacks"].values():
        assert attack["n"] == 13608
        assert all(x["hits"] < x["n"] for x in attack["by_panel"].values())


if __name__ == "__main__":
    import json

    print(json.dumps(replay(), indent=2))


def test_structural_limits_of_prefix_relocation():
    """The fixed rank witnesses cannot eliminate *all* single-bit signals.

    A diagnostic, not a requirement to keep the leak. A future family breaking
    these identities should replace this limitation proof.
    """
    from rq3 import structures as st
    from itertools import accumulate, product

    def bits(levels):
        return "".join("O" + "C" * k for k in st.closes(levels))

    q = (4, 5, 4, 4, 4)
    for p, layout, d in product((1, 11), range(4), (3, 4, 5)):

        def module(d, positive):
            return bits(
                st._six_module(q, 1, p, d, "15" if d != 5 else "33", positive, layout=layout)
            )

        yes, no = module(d, True), module(d, False)
        gap = list(accumulate(int(x == "O") - int(y == "O") for x, y in zip(yes, no, strict=True)))
        assert min(gap) == 0 and max(gap) == 1
        # At the first U whose root is observable, d3 and d4 differ at u+2.
        n = len(st._filling(q, p, "15", layout)[0])
        offset = 1 + 2 * n + 2
        a, b = module(3, True), module(4, True)
        assert a[:offset] == b[:offset] and (a[offset], b[offset]) == ("O", "C")


def test_single_event_residual_is_reproducible_without_a_query():
    """Audit only. Revisit this certificate when replacing the structural family."""
    from rq3 import structures as st
    from fractions import Fraction
    from itertools import product

    counts = defaultdict(set)
    q = [(4,)]
    for _ in range(4):
        q = [h + (u,) for h in q for u in range(4, h[-1] + 2)]
    for i, p, positive in product(range(4), (1, 11), (True, False)):
        for filling in q:
            bits = []
            for d in (3, 4, 5):
                left = st._six_module(
                    filling, 1, p, d, "33" if d == 5 else "15", positive, layout=i
                )
                letter = "".join("O" + "C" * k for k in st.closes(left))[18]
                bits.append(int(letter == "C"))
            counts[st._SIX_LAYOUTS[i], p].add((bits[1] - bits[0], bits[2] - bits[1]))
    # The bit itself may depend on Q. Its two *changes* never do.
    for (before, p), values in counts.items():
        expected = (0, 0) if len(before) < 2 else ((1, 0) if p == 1 else (0, 1))
        assert values == {expected}
    rates = [
        sum(
            next(iter(counts[st._SIX_LAYOUTS[i], p]))[j]
            for p in (1, 11)
            for i in (*range(6), *range(14))
        )
        for j in range(2)
    ]
    assert [Fraction(n, 40) for n in rates] == [Fraction(3, 10)] * 2
