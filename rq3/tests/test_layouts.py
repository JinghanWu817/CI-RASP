"""Regression probes on synthetic early/late skeletons. No official inputs."""

from collections import Counter, defaultdict

import pytest

from rq3 import structures as st


def _word(h):
    return "".join("O" + "C" * k for k in st.closes(h))


def _cost_rule(h):
    word = _word(h)
    start = 3 if word[2] == "C" else 23
    return 3 + (word[start + 2] == "C") + (word[start + 5] == "C")


def _anchors(trees):
    return (t for t in trees if t.variant.startswith("anchor-"))


def test_four_fifth_event_is_uninformative_in_both_directions():
    for r in (1, 2, 3):
        for tail in st._tails(r):
            c = (tail, (2,) * (8 - 2 * r))
            for i in range(28):
                obs = defaultdict(Counter)
                for tree in _anchors(st.four(r, c, layout=i)):
                    for q in tree.questions:
                        slot = tree.meta["placement"]["LR".index(q.side)]
                        obs[slot][_word(tree.levels[q.t :])[5]] += 1
                assert obs["B"] == obs["L"]


def test_old_tier_lookup_loses_its_order():
    # Includes the query-blind attack that fixes the first module.
    qq = ((4, 5, 4, 4, 4), (4, 5, 4, 5, 6))
    obs = defaultdict(Counter)
    for p in (1, 11):
        for i in (*range(6), *range(14)):
            for tree in _anchors(st.six(1, qq, p, layout=i)):
                obs[tree.meta["d"]][_cost_rule(tree.levels[2:])] += 1
    # Even relearning a label per predicted score should be close to chance.
    assert sum(max(t[c] for t in obs.values()) for c in (3, 4, 5)) <= 0.42 * 240
    means = [sum(a * b for a, b in t.items()) / sum(t.values()) for t in obs.values()]
    assert max(means) - min(means) < 1e-12


@pytest.mark.parametrize("panel", ("four", "six", "challenge"))
@pytest.mark.parametrize("short", (True, False))
def test_old_answer_probes_fail_on_each_panel(panel, short):
    from types import SimpleNamespace
    from ci_rasp.formats import render
    from rq3.probes import event_rule

    qq = ((4, 5, 4, 4, 4), (4, 5, 4, 5, 6))
    cnt = defaultdict(Counter)
    for i in range(12):
        group = {
            "four": st.four(2, st.four_pool(2)[i], layout=i),
            "six": st.six(2, qq, (1, 11)[i % 2], layout=i // 2),
            "challenge": st.challenge(2, st.challenge_pool()[i], "L", layout=i),
        }[panel]
        for tree in group:
            names = tuple(f"v{j:02d}" for j in range(len(tree.levels)))
            body = render(SimpleNamespace(levels=tree.levels, names=names), "A")
            for q in tree.questions:
                hit = event_rule(body, names[q.s], names[q.t], short) == q.yes
                cnt[q.yes][hit] += 1
    ba = sum(cell[True] / sum(cell.values()) for cell in cnt.values()) / 2
    assert 0.2 < ba < 0.8


def test_all_slot_moments_and_rehang_offsets():
    for slot, words in st._FOUR_SLOTS.items():
        for w in words:
            h = tuple(map(int, w))
            assert len(h) == 9 and sum(h) == 26
            degrees = [0] * 9
            stack = []
            for i, depth in enumerate(h):
                del stack[depth - 1 :]
                assert len(stack) == depth - 1
                if stack:
                    degrees[stack[-1]] += 1
                stack.append(i)
            assert max(h) == (4 if slot == "L" else 5)
            assert sorted(degrees) == [0, 0, 0, 0, 1, 1, 1, 2, 3]
            assert sum(k for k, n in zip(h, degrees) if n) == 12
    for r in (1, 2, 3):
        for tail in st._tails(r):
            # Padding cannot affect the module's structure or these queries.
            for i in range(12):
                for side in "LR":
                    trees = list(st.four(r, (tail, (2,) * (8 - 2 * r)), side, layout=i))
                    for t in trees:
                        if not t.variant.startswith("offset-"):
                            continue
                        pos = next(
                            x
                            for x in _anchors(trees)
                            if x.meta["placement"] == t.meta["placement"] and x.meta["pos"] == side
                        )
                        (q,) = t.questions
                        assert q.t not in st.paths(t.levels)[q.s]
                        assert q.t in st.paths(pos.levels)[q.s]
                        events, base = [_word(tree.levels[q.t :]) for tree in (t, pos)]
                        assert events[:21] != base[:21] and events[21] == base[21]
                        j = t.meta["offset_at"]
                        assert events[j] == base[j] == "O"


def _closed_signature(table, d, h, yes):
    # No metadata or hidden layout parameter, only opening order and
    # d-clipped runs strictly before s. Also check all lower tiers jointly.
    for budget in range(d, 6):
        sig = (budget, tuple(min(budget, c) for c in st.closes(h)[:-1]))
        assert table.setdefault(sig, yes) == yes


def test_clipped_readout_is_unique_over_the_entire_promise():
    qs = [(4,)]
    for _ in range(4):
        qs = [q + (v,) for q in qs for v in range(4, q[-1] + 2)]
    assert len(qs) == 42
    table = {}
    # Enumerate all ordered five-node Q forests, including those never
    # selected. The right/left modules and their names are interchangeable.
    for q in qs:
        for p in (1, 11):
            for i in range(4):
                assert st._SIX_LAYOUTS[i] not in st._SIX_LAYOUTS[:i]
                for g in ("15", "33"):
                    for d in (3, 4, 5):
                        for positive in (True, False):
                            for r in (1, 2, 3):
                                h = st._six_module(q, r, p, d, g, positive, layout=i)
                                _closed_signature(table, d, h, positive)
    assert set(st._SIX_LAYOUTS) == set(st._SIX_LAYOUTS[:4])
    # Width is recoverable from the two queried opening ranks. Tail
    # truncation in the opposite module cannot enter the local signature.
    costs = defaultdict(Counter)
    for r in (1, 2, 3):
        for i in range(12):
            windows = defaultdict(list)
            pos = {}
            for tree in st.challenge(r, st.challenge_pool()[0], "L", layout=i):
                d = tree.meta["d"]
                (q,) = tree.questions
                module = tree.levels[q.t : q.s + 1]
                assert tree.meta["width"] == len(module)
                assert tree.levels[q.t] == 3 and tree.levels[q.s] == 3 + r
                assert max(module) == 8 and (q.t in st.paths(tree.levels)[q.s]) == q.yes
                _closed_signature(table, d, module, q.yes)
                costs[d][_cost_rule(module)] += 1
                if q.yes:
                    pos[d] = module
                    continue
                assert [min(d - 1, c) for c in st.closes(module)] == [
                    min(d - 1, c) for c in st.closes(pos[d])
                ]
                diff = [
                    j
                    for j, (a, b) in enumerate(zip(_word(pos[d]), _word(module), strict=True))
                    if a != b
                ]
                assert max(diff) - min(diff) == d
                if windows[d]:
                    assert min(diff) - windows[d][-1] >= 9
                windows[d].append(max(diff))
            assert all(len(windows[d]) == 3 for d in (3, 4, 5))
    assert costs[3] == costs[4] == costs[5]


def test_all_six_layout_interventions_and_lower_bound():
    qs = ((4, 5, 4, 5, 6), (4, 5, 4, 4, 4))
    for layout in range(14):
        for p in (1, 11):
            trees = list(st.six(3, qs, p, "L", layout=layout))
            hist = defaultdict(set)
            windows = {}
            for tree in trees:
                m = tree.meta
                d = m["d"]
                q = tree.questions[0]
                h = tree.levels[q.t : q.s + 1]
                if q.kind in ("anchor", "alt_p"):
                    hist[m["p"]].add(tuple(sorted(st.closes(tree.levels))))
                    if m["pos"] == "L":
                        pos = h
                    else:
                        assert [min(d - 1, c) for c in st.closes(h)] == [
                            min(d - 1, c) for c in st.closes(pos)
                        ]
                        diff = [
                            j
                            for j, (a, b) in enumerate(zip(_word(pos), _word(h), strict=True))
                            if a != b
                        ]
                        windows[m["p"], d] = diff
                if q.kind == "x":
                    anchor = next(
                        t for t in _anchors(trees) if t.meta["d"] == d and t.meta["pos"] == "L"
                    )
                    base = anchor.levels[q.t : q.s + 1]
                    assert (
                        q.t not in st.paths(tree.levels)[q.s]
                        and q.t in st.paths(anchor.levels)[q.s]
                    )
                    u, v = m["u_at"], m["v_at"]
                    assert h[u : v + 7] == base[u : v + 7]
                    a, b = _word(base), _word(h)
                    assert a[1:3] == b[1:3]
                    diff = [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                    assert diff == [2 * m["x_at"] - 1, 2 * m["x_at"] + 1]
            assert len(hist[1]) == len(hist[11]) == 1
            for d in (3, 4, 5):
                assert min(windows[11, d]) - max(windows[1, d]) >= 9
