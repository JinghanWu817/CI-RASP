"""Small synthetic fixtures and combinatorial checks, never a study bank."""

from collections import Counter, defaultdict
from random import Random

import pytest

from ci_rasp.data import trees
from rq3 import appendix_panels as panels
from rq3 import structures as st


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return groups


@pytest.fixture(scope="module")
def rows():
    used = set()
    calibration = list(panels.generate(42, True, used, small=True))
    assert {r["shape"] for r in calibration} == used
    old = used.copy()
    test = list(panels.generate(42, False, used, small=True))
    assert old.isdisjoint({r["shape"] for r in test})
    assert used == old | {r["shape"] for r in test}
    assert Counter(r["panel"] for r in test) == {
        "natural": 160,
        "paired": 160,
        "extra": 40,
        "four": 3 * 126,
        "six": 3 * 211,
        "challenge": 3 * 12,
    }
    return test


def test_holdout_exclusions_and_invariants(rows):
    assert len(grouped(rows, "block", "variant", "query", "fmt")) == len(rows)
    for group in grouped(rows, "shape").values():
        assert len(grouped(group, "block")) == 1
    for group in grouped(rows, "block").values():
        names = group[0]["names"]
        assert len(names) == len(set(names))
        assert all(row["names"] == names for row in group)
    for row in rows:
        assert not trees.train_allowed(row["src"], row["dst"])
        h = row["levels"]
        if len(h) == 40:
            assert trees.shape_key(h) == row["shape"]
        else:
            assert len(h) == 64 and len(row["shape"]) == 32
        if row["panel"] in ("four", "six", "challenge"):
            assert row["src_depth"] == 3 + row["r"] and row["dst_depth"] == 3
            assert row["dist"] == row["r"] + 2 * (row["answer"] == "No")
            assert row["h"] == (7 if row["kind"] == "LL" else 8)


def test_natural_and_regular_flips(rows):
    for group in grouped((r for r in rows if r["fmt"] == "A"), "block").values():
        first = group[0]
        if first["panel"] in ("natural", "extra"):
            assert len(group) == 4 and len(grouped(group, "s")) == 1
            depths = grouped(group, "dst_depth")
            assert len(depths) == 2
            assert max(depths)[0] - min(depths)[0] == 1
            for pair in depths.values():
                assert sorted(r["answer"] for r in pair) == ["No", "Yes"]
                assert all(
                    r["t"] < r["s"] and r["levels"][r["t"] + 1] > r["dst_depth"] for r in pair
                )
        if first["panel"] == "paired":
            q = {r["kind"]: r for r in group}
            a, s, t, b = (q[k] for k in ("anchor", "source", "target", "tree"))
            assert s["src"] != a["src"] == t["src"] == b["src"]
            assert t["dst"] != a["dst"] == s["dst"] == b["dst"]
            assert s["src_depth"] == a["src_depth"] == b["src_depth"]
            assert t["dst_depth"] == a["dst_depth"] == b["dst_depth"]
            assert a["answer"] != s["answer"] == t["answer"] == b["answer"]
            assert a["levels"] == s["levels"] == t["levels"] != b["levels"]

            def leaf_flags(h):
                return [x >= y for x, y in zip(h, h[1:])]

            assert leaf_flags(a["levels"]) == leaf_flags(b["levels"])


def _events(row):
    i = row["start"]
    levels = tuple(row["levels"][i : i + row["width"]])
    return "".join("O" + "C" * n for n in st.closes(levels))[:-2]


def test_diagnostic_matrices_and_interventions(rows):
    for group in grouped(
        (r for r in rows if r["panel"] in ("four", "six") and r["fmt"] == "A"), "block"
    ).values():
        four = group[0]["panel"] == "four"
        expected = (
            dict(anchor=8, balance=16, LL=4, BB=4, double=4, cross=4, offset=2)
            if four
            else dict(anchor=12, balance=24, alt_p=12, x=3, swap_g=8, double=6, cross=6)
        )
        assert Counter(r["kind"] for r in group) == expected
        matrices = grouped((r for r in group if r["kind"] in ("anchor", "balance")), "variant")
        for matrix in matrices.values():
            assert len(matrix) == 6
            for field in ("s", "t"):
                for pair in grouped(matrix, field).values():
                    assert sorted(r["answer"] for r in pair) == ["No", "Yes"]
        axis = "placement" if four else "d"
        anchors = grouped((r for r in group if r["kind"] == "anchor"), axis, "side", "answer")
        for r in group:
            if r["kind"] not in ("offset", "x", "double"):
                continue
            truth = "No" if r["kind"] == "double" else "Yes"
            (orig,) = anchors[r[axis], r["side"], truth]
            i = r["other"]
            assert r["levels"][i : i + r["width"]] == orig["levels"][i : i + r["width"]]
            assert (r["src"], r["dst"]) == (orig["src"], orig["dst"])
            assert r["answer"] != truth
            if r["kind"] == "offset":
                assert _events(r)[21] == _events(orig)[21]
                at = r["offset_at"]
                assert _events(r)[at] == _events(orig)[at] == "O"
                assert at == 2 * (r["v"] - r["start"]) - 1
            elif r["kind"] == "x":
                lo = 2 * (r["x"] - r["start"])
                assert r["levels"][r["x"]] == 3 and orig["levels"][r["x"]] == 4
                assert r["levels"][r["u"] : r["v"] + 7] == orig["levels"][r["u"] : r["v"] + 7]
                changes = [
                    j for j, (x, y) in enumerate(zip(_events(r), _events(orig)), 1) if x != y
                ]
                assert min(changes) == lo and max(changes) <= lo + 2


def test_three_site_event_envelopes(rows):
    for (_, d), group in grouped(
        (r for r in rows if r["panel"] == "challenge"), "block", "d"
    ).items():
        pos, *negative = sorted(group, key=lambda r: r["site"])
        assert [r["answer"] for r in [pos, *negative]] == ["Yes", "No", "No", "No"]
        assert len(grouped(group, "s", "t")) == 1
        end = None
        cursor = 0
        for row, gap, size in zip(negative, pos["gaps"], pos["probe_sizes"], strict=True):
            cursor += gap + size
            lo = 2 + 2 * cursor
            window = (lo, lo + d)
            cursor += d
            if end is not None:
                assert lo - end >= 9
            end = lo + d
            diff = [i for i, (x, y) in enumerate(zip(_events(pos), _events(row)), 1) if x != y]
            assert (min(diff), max(diff)) == window


def test_symbolic_capacity_and_balanced_cells():
    # No queries, randomly assigned names, prompts or study seed in this check.
    for r, capacity in enumerate((144, 110, 45), 1):
        codes = {
            st.shape_key(
                (1, 2)
                + st._four_module("B", tail, True, False)
                + st._four_module("L", tail, False, False)
                + padding
            )
            for tail, padding in st.four_pool(r)
        }
        assert len(codes) == capacity >= 41
    assert len(st.challenge_pool()) == 20 >= 13
    assert len(st.six_pool()) == 210 >= 41
    assert sum(any((1, 2) in q for q in pair) for pair in st.six_pool()) == 74 >= 13
    for panel in ("four", "six", "challenge"):
        cells = panels._schedule(panel, False, Random(314))
        assert Counter(s for p, s in cells if s) == {"L": 6, "R": 6}
        assert len(cells) == (12 if panel == "challenge" else 40)
        if panel == "six":
            assert Counter(p for p, s in cells) == {1: 20, 11: 20}
            assert Counter(p for p, s in cells if s) == {1: 6, 11: 6}


def test_selection_on_a_fixed_skeleton_and_capacity_guard(monkeypatch):
    def select(variants):
        a, b = next(variants), next(variants)
        assert a[0]["names"] != b[0]["names"]
        assert [r["levels"] for r in a] == [r["levels"] for r in b]
        b[0]["name_choice"] = {"selected": 2}
        return b

    def one(excluded, choose):
        return list(panels._structures(42, "mock", "four", 3, True, excluded, choose))

    rows = one(set(), select)
    assert all(r["name_choice"] == {"selected": 2} for r in rows)
    assert rows == one(set(), select)
    monkeypatch.setattr(panels, "MAX_STRUCTURES", 1)
    with pytest.raises(RuntimeError, match="no legal skeleton"):
        one({rows[0]["shape"]}, None)


def test_six_mirror_witness_and_alternate_position(rows):
    subset = [
        r
        for r in rows
        if r["panel"] == "six" and r["fmt"] == "A" and r["kind"] in ("anchor", "alt_p")
    ]
    for (_, d, _), group in grouped(subset, "block", "d", "side").items():
        assert {r["p"] for r in group} == {1, 11}
        assert len(grouped(group, "src", "dst")) == 1
        for (p,), pair in grouped(group, "p").items():
            a, b = sorted(pair, key=lambda r: r["answer"], reverse=True)
            assert [a["answer"], b["answer"]] == ["Yes", "No"]
            ca, cb = st.closes(a["levels"]), st.closes(b["levels"])
            assert (ca[a["u"] + 7], ca[a["v"] + 6]) == (d - 1, d)
            assert (cb[b["u"] + 7], cb[b["v"] + 6]) == (d, d - 1)
            assert all(min(i, d - 1) == min(j, d - 1) for i, j in zip(ca, cb))
            changed = [j for j, (x, y) in enumerate(zip(_events(a), _events(b)), 1) if x != y]
            n = a["prefix"]
            assert n == b["prefix"] and 0 <= n - p + 1 <= 2
            assert min(changed) == 18 + 2 * n and max(changed) <= 31 + 2 * n - (d - 1)
    for group in grouped(subset, "block", "p").values():
        assert len({tuple(sorted(st.closes(r["levels"]))) for r in group}) == 1
