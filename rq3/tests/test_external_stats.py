"""Tiny invented trees and receipts. No taxdump, tokenizer or model."""

import json

import pytest

from rq3.external_stats import summarize

FORMATS = ("A", "H", "N", "NH", "MD", "JI", "JC", "JF")
SETTINGS = ("gemma26-off", "granite8-off", "gemma26-on", "granite8-on")


def _tree(root=1, h=4, parent=900, settings=("gemma26-off",)):
    levels = [1, 2, 3, 2, 3, 4, 3, 4] + list(range(5, h + 1))
    scientific = [
        "n_Root",
        "n_Ab.2Eoo",
        "n_One",
        "n_Ab.5Fcd",
        "n_Pect",
        "n_Two",
        "n_Ab",
        "n_Ab.5Fcd_Zed",
    ] + [f"n_extra{i}" for i in range(h - 4)]
    names_by_view = dict(
        anonymous=[f"v{i}" for i in range(len(levels))],
        scientific=scientific,
        permuted=scientific[1:] + scientific[:1],
        prior=scientific,
    )
    rows = []
    for setting in settings:
        on = setting.endswith("-on")
        for view, names in names_by_view.items():
            if on and view in ("permuted", "prior"):
                continue
            for fmt in ("prior",) if view == "prior" else FORMATS:
                for q, t in enumerate((1, 3, 4, 6)):
                    rows.append(
                        dict(
                            id=f"{setting}/{root}/{view}/{fmt}/{q}",
                            panel="ncbi",
                            setting=setting,
                            block=f"test-ncbi-{root}",
                            root_taxid=root,
                            parent_taxid=parent,
                            shape=f"shape{root}",
                            h=h,
                            levels=levels,
                            names=names,
                            view=view,
                            variant=view,
                            fmt=fmt,
                            query=str(q),
                            s=7,
                            t=t,
                            src=names[7],
                            dst=names[t],
                            answer="Yes" if q % 2 else "No",
                            correct=1,
                            missing=False,
                            invalid=False,
                            truncated=False,
                            I=100,
                            O=10,
                            T=6 if on else None,
                            U=110,
                            cap=40,
                            all_attempt_seconds=1.0,
                            timing_complete=True,
                        )
                    )
    return rows


def test_tree_weighted_directional_gains_and_parent_clusters():
    rows = _tree() + _tree(2) + _tree(3, 5, 901)
    for row in rows:
        if row["view"] == "anonymous" and row["query"] == "0":
            row["correct"] = int(row["root_taxid"] == 3 and row["fmt"] in ("N", "NH"))
    result = summarize(rows, seed=54, draws=200)
    assert result["n"] == 3 and result["by_height"] == {4: 2, 5: 1}
    assert result["parents"] == 2
    a = result["settings"]["gemma26-off"]["anonymous"]
    assert a["P"]["n"] == 3
    assert a["P"]["estimate"] == pytest.approx(0.2)
    assert a["P"]["ci95"] == pytest.approx([0.2, 0.2])
    assert a["P"]["parent_ci95"] == pytest.approx([0, 0.6])
    assert a["P"]["by_height"] == pytest.approx({4: 0, 5: 0.6})
    assert a["B12"]["estimate"] == pytest.approx(1 / 3)
    assert a["B6"]["estimate"] == a["B2"]["estimate"] == 0
    assert a["hits"] == 12 and len(a["pairs"]) == 20
    assert a["pairs"]["N-H"]["cells"] == {"00": 2, "10": 1, "01": 0, "11": 0}
    assert a["J"]["H"]["estimate"] == 0 and a["accuracy"]["H"]["estimate"] == 0.75
    assert "passed" not in a
    assert result == summarize(rows[::-1], seed=54, draws=200)
    json.dumps(result, allow_nan=False)


def test_parent_is_a_single_cluster_even_when_crossing_heights():
    rows = []
    for i in range(16):
        part = _tree(i + 1, h=4 + (i % 2), parent=900 + (i // 8))
        for row in part:
            row["correct"] = int(i < 8)
        rows.extend(part)
    effect = summarize(rows, draws=1000)["settings"]["gemma26-off"]["anonymous"]["J"]["N"]
    assert effect["estimate"] == 0.5
    assert effect["parent_ci95"] == [0, 1]
    assert 0 < effect["ci95"][0] < 0.5 < effect["ci95"][1] < 1


def test_interactions_are_within_tree_and_keep_paired_costs():
    rows = _tree(settings=SETTINGS) + _tree(2, parent=901, settings=SETTINGS)
    for r in rows:
        real = r["view"] == "scientific"
        if r["setting"].startswith("gemma26"):
            r["correct"] = int(
                (real and r["fmt"] == "A") or (r["view"] == "anonymous" and r["fmt"] == "H")
            )
        if r["fmt"] == "N":
            i = 130 if real else 102
            r.update(I=i, O=6, U=i + 6, all_attempt_seconds=1.5)
            if r["setting"].endswith("-on"):
                r["T"] = 2
    result = summarize(rows, draws=50)
    assert result["complete"]
    on = result["settings"]["gemma26-on"]
    off = result["settings"]["gemma26-off"]
    assert "permuted" not in on and "prior" not in on
    assert result["settings"]["granite8-on"]["anonymous"]["P"]["estimate"] == 0
    a = off["anonymous"]
    assert a["B12"]["estimate"] == pytest.approx(-1 / 6)
    assert a["B6"]["estimate"] == a["B2"]["estimate"] == 0.5
    assert a["P"]["estimate"] == pytest.approx(0.1)
    assert off["scientific_minus_permuted"]["pairs"]["H-A"]["estimate"] == -1
    assert off["permuted_minus_anonymous"]["pairs"]["H-A"]["estimate"] == -1
    assert on["scientific_minus_anonymous"]["pairs"]["H-A"]["estimate"] == -2
    costs = on["scientific"]["tradeoffs"]["N-A"]
    for metric, want in dict(I=30, T=-4, O=-4, U=26, gpu_seconds=1).items():
        assert costs[metric]["estimate"] == want
    assert on["anonymous"]["tradeoffs"]["N-A"]["U"]["estimate"] == -2
    delta = on["scientific_minus_anonymous"]["tradeoffs"]["N-A"]
    assert delta["U"]["estimate"] == 28 and delta["O"]["estimate"] == 0
    assert off["scientific"]["costs"]["N"]["gpu_seconds"]["estimate"] == 3
    assert "T" not in off["scientific"]["costs"]["N"]


def test_lexical_rules_use_decoded_names_once_per_tree_and_prior_is_separate():
    rows = _tree(settings=SETTINGS)
    for r in rows:
        if r["view"] == "prior" and r["query"] == "0":
            r["invalid"] = True
    result = summarize(rows, draws=20)
    prior = result["settings"]["granite8-off"]["prior"]
    assert prior["J"]["estimate"] == 0 and prior["accuracy"]["estimate"] == 0.75
    lexical = result["lexical"]
    assert lexical["scientific"]["substring"]["J"]["estimate"] == 1
    # Decoded prefix lengths 2,5,0,2. One true and one false tied for second.
    lcp = lexical["scientific"]["lcp"]
    assert lcp["accuracy"]["n"] == 1 and lcp["accuracy"]["estimate"] == 0.75
    assert lcp["J"]["estimate"] == 0.5
    assert lexical["permuted"]["lcp"]["J"]["estimate"] == pytest.approx(1 / 6)
    assert "n_Ab" not in json.dumps(result)


def test_missing_receipt_bounds_and_unknown_thoughts_keep_costs_separate():
    rows = _tree(settings=("gemma26-on",))
    for r in rows:
        if r["view"] == "scientific" and r["query"] == "1":
            if r["fmt"] == "A":
                r.update(missing=True, timing_complete=False)  # stale receipt fields
            if r["fmt"] == "H":
                r["T"] = None
            if r["fmt"] == "MD":
                r["truncated"] = True
    result = summarize(rows, draws=20)
    assert not result["complete"]
    setting = result["settings"]["gemma26-on"]
    real = setting["scientific"]
    assert real["P"]["estimate"] is None and real["hits"] is None
    assert real["P"]["range"] == pytest.approx([0.2, 0.4])
    assert real["J"]["MD"]["estimate"] == 0
    assert real["costs"]["MD"]["O"]["estimate"] == 10
    assert real["costs"]["A"]["I"]["estimate"] == 100
    assert real["costs"]["A"]["gpu_seconds"]["estimate"] is None
    assert real["costs"]["H"]["O"]["estimate"] == 10
    assert real["costs"]["H"]["T"]["range"] == [4.5, 7]
    assert real["tradeoffs"]["H-A"]["U"]["range"] == [-7.5, 2.5]
    delta = setting["scientific_minus_anonymous"]
    assert delta["pairs"]["H-A"]["range"] == [0, 1]
    assert delta["tradeoffs"]["H-A"]["T"]["range"] == [-10, 2.5]
    assert delta["pairs"]["H-A"]["ci95"] is None


def test_absent_cell_cannot_change_paired_roster():
    rows = _tree() + _tree(2)
    rows = [
        r
        for r in rows
        if not (r["root_taxid"] == 2 and r["view"] == "scientific" and r["fmt"] == "JI")
    ]
    result = summarize(rows, draws=10)["settings"]["gemma26-off"]
    effect = result["scientific_minus_anonymous"]["pairs"]["JI-JF"]
    assert effect["n"] == 2 and effect["missing"] == 1
    assert effect["estimate"] is None and effect["range"] == [-0.5, 0]
    assert result["scientific"]["pairs"]["H-A"]["estimate"] == 0


@pytest.mark.parametrize(
    "change",
    [
        dict(t=6),
        dict(answer="Yes"),
        dict(parent_taxid=12),
        dict(h=5),
        dict(src="v0"),
        dict(variant="scientific"),
        dict(panel="natural"),
    ],
)
def test_mismatched_pair_identity_is_rejected(change):
    rows = _tree()
    rows[0].update(change)
    with pytest.raises(ValueError):
        summarize(rows, draws=10)


def test_duplicate_requests_are_rejected_even_with_distinct_ids():
    rows = _tree()
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [dict(rows[0], id="other")], draws=10)


def test_opposite_advantages_cancel_exactly_before_direction_normalization():
    rows = _tree() + _tree(2) + _tree(3)
    # Across the three trees, directional numerators +6, -4, -2 sum to zero.
    for r in rows:
        winners = {1: ("N",), 2: ("MD",), 3: ("H", "MD")}[r["root_taxid"]]
        r["correct"] = int(r["fmt"] in winners)
    p = summarize(rows, draws=200)["settings"]["gemma26-off"]["anonymous"]["P"]
    assert p["estimate"] == 0 and p["range"] == [0, 0]


def test_cost_uses_template_and_generation_once_and_never_counts_retry_time_twice():
    rows = _tree()
    for r in rows:
        r.update(amortized_seconds=0.75, device_seconds=30.0, attempts=2)
        r.pop("U")
    a = summarize(rows, draws=5)["settings"]["gemma26-off"]["anonymous"]
    assert a["costs"]["H"]["U"]["estimate"] == 110
    assert a["costs"]["H"]["gpu_seconds"]["estimate"] == 2
    rows[0]["U"] = 120
    with pytest.raises(ValueError):
        summarize(rows, draws=5)
