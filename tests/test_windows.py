"""Synthetic first-stage observations only. No bank generation or model creation."""

from itertools import product

import pytest

from ci_rasp.formats import FORMATS
from ci_rasp.rq2.windows import accept_v, fixed, parent_minima, select_w


def _counts(*hits):
    return {1000 * i: v for i, v in enumerate(hits, 1)}


def _rows(w=True, tau=5000):
    decays, seeds = ((0.1, 0.3), range(100, 104)) if w else ((0.1,), range(200, 202))
    cells = [*product((2, 3, 4, 6), ("rope", "nope"), ("mix",))]
    cells += [(4, "rope", fmt) for fmt in FORMATS]
    for wd, seed, (depth, pe, fmt) in product(decays, seeds, cells):
        job = dict(wd=wd, seed=seed, depth=depth, pe=pe, fmt=fmt)
        if fmt == "mix":
            end = 24000 if w and (depth, pe) == (4, "rope") else 2000
            formats = FORMATS
        else:
            end = 24000 if w else tau
            formats = (fmt,)
        curve = {t: dict.fromkeys(formats, 7600) for t in range(1000, end + 1, 1000)}
        if w:
            yield job, curve
        else:
            yield job, ({k: v.copy() for k, v in curve.items()} if fmt == "mix" else {}), curve


def _records(rows, **match):
    return [r for r in rows if all(r[0][k] == v for k, v in match.items())]


@pytest.mark.parametrize("current, passes", [(7600, True), (7599, False)])
def test_three_consecutive(current, passes):
    r = fixed(_counts(current, 7900, 7900), 3000)
    assert r["passed"] is passes and r["below_95"] is not passes
    assert r["first_pass"] == (2000 if passes else 3000)


def test_high_exemption_and_drop_boundaries():
    # 99.5% -> 97.4%. The raw loss is still reported.
    r = fixed(_counts(7960, 7960, 7792, 7792), 4000)
    assert r["passed"] and r["high_exempt"] and r["drop"] == 0.021
    assert r["tolerance"] == 0.03 and not r["drop_exceeded"]
    assert fixed(_counts(8000, 8000, 7760), 3000)["passed"]
    r = fixed(_counts(8000, 8000, 7759), 3000)
    assert r["drop_exceeded"] and not r["below_95"] and r["status"] == "UNSTABLE_FIXED"
    assert fixed(_counts(7760, 7760, 7600), 3000)["passed"]
    assert not fixed(_counts(7761, 7761, 7600), 3000)["passed"]
    r = fixed(_counts(8000, 8000, 7500), 3000)
    assert r["below_95"] and r["drop_exceeded"] and r["status"] == "BELOW_GATE_FIXED"
    assert not fixed(_counts(8000, 8000, 7500, 7800, 7800), 5000)["passed"]
    assert fixed(_counts(7600, 8000, 7600), 3000)["drop"] == 0


def test_fixed_uses_only_prefix_and_requires_valid_counts():
    all_hits = _counts(*([7550] * 21 + [7600] * 3))
    assert fixed(all_hits, 3000)["first_pass"] is None
    assert fixed(all_hits, 24000)["first_pass"] == 23000
    assert fixed(all_hits, 24000)["passed"]
    for invalid in (0.99, 7600.0, True, -1, 8001):
        with pytest.raises(ValueError):
            fixed(_counts(invalid, 7900, 7900), 3000)
    for tau in (2000, 3300, 25000):
        with pytest.raises(ValueError):
            fixed(all_hits, tau)
    del all_hits[17000]
    with pytest.raises(ValueError):
        fixed(all_hits, 24000)


def test_w_ranking_and_parent_independence():
    rows = list(_rows())
    parent = _records(rows, wd=0.1, fmt="mix", depth=4, pe="rope")
    parent[0][1][3000]["N"] = 7199
    choice = select_w(rows)
    assert (choice["wd"], choice["tau"]) == (0.1, 3000)
    assert len(choice["candidates"]) == 44 and choice["c_parent"]["below_90"] == ["N"]
    assert choice["c_parent"]["worst_seed"]["N"] == 100
    # Prefer more single-format passes, then earlier time, then mixed passes.
    for wd in (0.1, 0.3):
        for _, curve in _records(rows, wd=wd, fmt="N", seed=100):
            curve[1000]["N"] = 7599
    _, mix = _records(rows, wd=0.1, fmt="mix", depth=2, pe="rope", seed=100)[0]
    mix.update({t: dict.fromkeys(FORMATS, 7500) for t in range(1000, 24001, 1000)})
    assert select_w(rows)["wd"] == 0.3
    _records(rows, wd=0.3, fmt="N", seed=100)[0][1][2000]["N"] = 7599
    choice = select_w(reversed(rows))
    assert (choice["wd"], choice["tau"]) == (0.1, 4000)
    assert choice["candidates"][0]["eligible"]
    assert choice["candidates"][0]["b_pass"] == 31
    assert choice["candidates"][0]["details"][0]["below_95"]


def test_w_no_window_if_one_format_or_mixed_cell_is_missing_coverage():
    rows = list(_rows())
    for seed in (100, 101):
        for frame in _records(rows, wd=0.1, seed=seed, fmt="JI")[0][1].values():
            frame["JI"] = 7599
        for frame in _records(rows, wd=0.3, seed=seed, fmt="mix", depth=4, pe="rope")[0][
            1
        ].values():
            frame["A"] = 7599
    r = select_w(rows)
    assert r["tau"] is None and r["wd"] is None and r["c_parent"] is None
    assert r["candidates"][0]["b_pass"] == r["candidates"][-1]["a_pass"] == 30


def test_w_missing_or_extra_frames_and_cells():
    rows = list(_rows())
    with pytest.raises(ValueError):
        select_w(rows[:-1])
    with pytest.raises(ValueError):
        select_w(rows + [rows[0]])
    for row in (rows[0], rows[-1], _records(rows, fmt="mix", depth=4, pe="rope")[0]):
        end = max(row[1])
        value = row[1].pop(end)
        with pytest.raises(ValueError):
            select_w(rows)
        row[1][end] = value
    rows[0][1][3000] = rows[0][1][2000]
    with pytest.raises(ValueError):
        select_w(rows)


def test_v_count_coverage_and_floor_are_separate():
    rows = list(_rows(w=False))
    fmt = _records(rows, fmt="MD")
    fmt[0][2][5000]["MD"] = 7360
    v = accept_v(rows, 0.1, 5000)
    assert v["approved"] and v["counts"]["b_pass"] == 15 and v["counts"]["b_min"] == 0.92
    fmt[0][2][5000]["MD"] = 7359
    v = accept_v(rows, 0.1, 5000)
    assert v["checks"]["b_count"] and not v["checks"]["b_floor"] and not v["approved"]
    fmt[0][2][5000]["MD"] = 7360
    fmt[1][2][3000]["MD"] = 7599
    v = accept_v(rows, 0.1, 5000)
    assert not v["approved"] and not v["checks"]["b_coverage"] and v["checks"]["b_floor"]
    fmt[1][2][3000]["MD"] = 7600
    _records(rows, fmt="N")[0][2][3000]["N"] = 7599
    v = accept_v(rows, 0.1, 5000)
    assert not v["approved"] and v["checks"]["b_coverage"]


def test_v_uses_same_two_frames_on_both_panels():
    rows = list(_rows(w=False))
    mixed = _records(rows, fmt="mix", depth=4, pe="rope")
    mixed[0][2][1000]["JI"] = 7599
    assert accept_v(rows, 0.1, 5000)["counts"]["a_pass"] == 15
    mixed[1][2][2000]["MD"] = 7599
    v = accept_v(rows, 0.1, 5000)
    assert not v["approved"] and not v["checks"]["a_coverage"]
    with pytest.raises(ValueError):
        accept_v(rows, 0.3, 5000)
    with pytest.raises(ValueError):
        accept_v(rows, 0.1, 4000)
    del mixed[1][2][1000]["H"]
    with pytest.raises(ValueError):
        accept_v(rows, 0.1, 5000)


def test_v_parent_minimum_requires_both_full_trajectories():
    parents = []
    for seed in (200, 201):
        job = dict(seed=seed, depth=4, pe="rope", fmt="mix", wd=0.3)
        parents.append((job, {t: dict.fromkeys(FORMATS, 7200) for t in range(1000, 24001, 1000)}))
    parents[1][1][17000]["NH"] = 7199
    report = parent_minima(parents, 17000)
    assert report["below_90"] == ["NH"]
    assert report["minimum"]["N"] == 0.90 and report["worst_seed"]["NH"] == 201
    with pytest.raises(ValueError):
        parent_minima(parents[:1], 17000)
    del parents[0][1][24000]
    with pytest.raises(ValueError):
        parent_minima(parents, 17000)
