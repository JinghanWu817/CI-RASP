"""Exercise the external panel only on invented taxonomies, with no network access."""

import hashlib
from collections import Counter, defaultdict
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from ci_rasp.data import trees
from ci_rasp.formats import FORMATS, render
from rq3 import ncbi


def test_name_escaping_is_injective_and_canonical():
    name = "A_B. mülleri-1/2"
    label = "n_A.5FB.2E_m.C3.BClleri.2D1.2F2"
    assert ncbi.encode_name(name) == label
    assert ncbi.decode_name(label) == name
    assert ncbi.encode_name("A B") != ncbi.encode_name("A_B")
    for bad in ("", "a", "n_", "n_.", "n_.2e", "n_.20", "n_.FF", "n_A<", "n_é"):
        with pytest.raises(ValueError):
            ncbi.decode_name(bad)


@pytest.mark.parametrize("fmt", FORMATS)
def test_render_preserves_exact_grammar_and_detects_invalid_names(fmt):
    levels = (1, 2, 3, 2)
    ids = ("v01", "v100", "v02", "v49")
    row = dict(fmt=fmt, names=ids, levels=levels)
    reference = render(SimpleNamespace(**row), fmt)
    assert ncbi.render(row) == reference
    labels = tuple(map(ncbi.encode_name, ("X v100", "X v100 a", "x_y", "a.b")))
    named = ncbi.render(dict(row, names=labels))
    assert ncbi.parse(named, fmt) == (levels, labels)
    assert named.count(labels[-1]) == (2 if fmt in ("N", "NH") else 1)
    with pytest.raises(ValueError):
        ncbi.parse(named.rstrip(), fmt)
    for bad in (labels[:-1], labels[:-1] + (labels[0],), labels[:-1] + ("n_bad/>",)):
        with pytest.raises(ValueError):
            ncbi.render(dict(row, names=bad))


def _archive(tmp_path, monkeypatch, *, broken=None):
    """Each eligible root has two children with two internal children apiece."""
    parents, labels = {1: 1}, {1: "root"}
    subtrees = {}

    def node(parent):
        i = len(parents) + 1
        labels[i] = f"Taxon {i} β_1."
        parents[i] = parent
        return i

    def tree(h, n, parent=1):
        root = node(parent)
        for _ in range(2):
            branch = node(root)
            for _ in range(2):
                last = branch
                for _ in range(h - 2):
                    last = node(last)
        while len(parents) - root + 1 < n:
            node(root)
        subtrees[root] = set(range(root, root + n))
        return root

    for h in (4, 5, 6, 7):
        for n in (35, 40, 45):
            tree(h, n, node(1) if n == 35 else 1)  # 36-node wrapper is ineligible.
    tree(4, 40)  # Unordered shape duplicate.
    duplicate = tree(4, 36)
    labels[duplicate] = labels[duplicate + 1]
    tree(4, 34)
    tree(4, 46)
    if broken == "orphan":
        parents[2] = 99999
    if broken == "missing":
        del labels[3]
    data = {
        "nodes.dmp": "".join(
            f"{n}\t|\t{p}\t|\tno rank\t|\n" for n, p in reversed(parents.items())
        ).encode(),
        "names.dmp": b"3\t|\tAlias\t|\t\t|\tsynonym\t|\n"
        + "".join(
            f"{n}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for n, name in labels.items()
        ).encode(),
    }
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as archive:
        for file, body in data.items():
            archive.writestr(file, body)
    data[ncbi.SNAPSHOT] = path.read_bytes()
    for file, body in data.items():
        monkeypatch.setitem(ncbi.SHA256, file, hashlib.sha256(body).hexdigest())
    return path, parents, labels, subtrees


@pytest.mark.parametrize("bad", ["nodes.dmp", "names.dmp", "zip"])
def test_rejects_tampered_source_before_admission(tmp_path, monkeypatch, bad):
    path, *_ = _archive(tmp_path, monkeypatch)
    monkeypatch.setitem(ncbi.SHA256, ncbi.SNAPSHOT if bad == "zip" else bad, "0" * 64)
    used = {"existing"}
    with pytest.raises(ValueError, match="SHA"):
        ncbi.build(path, 31, used)
    assert used == {"existing"}


@pytest.mark.parametrize("broken", ["orphan", "missing"])
def test_rejects_disconnected_nodes_or_missing_scientific_names(tmp_path, monkeypatch, broken):
    path, *_ = _archive(tmp_path, monkeypatch, broken=broken)
    with pytest.raises(ValueError):
        ncbi.build(path, 31, set())


def test_shrink_disjointness_holdout_and_replay(tmp_path, monkeypatch):
    path, parents, labels, subtrees = _archive(tmp_path, monkeypatch)
    used = set()
    catalog, report = ncbi.build(path, 31, used)
    assert report["calibration_trees"] == 4
    assert report["selected"] == {"4": 2, "5": 2, "6": 2, "7": 2}
    assert report["test_trees"] == 8
    assert report["counts"]["4"]["complete"] == 5
    assert report["counts"]["4"]["homonyms"] == 1
    assert report["counts"]["4"]["deduplicated"] == 3
    assert len(used) == len(catalog) == 12
    assert ncbi.build(path, 31, set()) == (catalog, report)
    other, _ = ncbi.build(path, 32, set())
    assert [t["root_taxid"] for t in other] == [t["root_taxid"] for t in catalog]
    seen = set()
    for cal in (True, False):
        grouped = defaultdict(list)
        for r in ncbi.generate(catalog, cal):
            assert r["split"] == ("calibration" if cal else "test")
            assert r["panel"] == r["kind"] == "ncbi"
            assert r["block"] == f"{r['split']}-ncbi-{r['root_taxid']}"
            assert r["view"] == r["variant"]
            assert r["src"] == r["names"][r["s"]]
            assert r["dst"] == r["names"][r["t"]]
            grouped[r["root_taxid"]].append(r)
        assert len(grouped) == (4 if cal else 8)
        for root, rows in grouped.items():
            assert Counter(r["view"] for r in rows) == {
                "anonymous": 32,
                "scientific": 32,
                "permuted": 32,
                "prior": 4,
            }
            first = rows[0]
            assert first["parent_taxid"] == parents[root]
            nodes = first["taxids"]
            assert nodes[0] == root and set(nodes) == subtrees[root]
            assert not (seen & set(nodes))
            seen.update(nodes)
            if len(nodes) == 40:
                assert first["shape"] == trees.shape_key(first["levels"])
            assert first["shape"] in used
            actual = [ncbi.encode_name(labels[n]) for n in nodes]
            queries = {}
            for row in rows:
                s, t, q = row["s"], row["t"], row["query"]
                assert row["levels"] == first["levels"]
                assert row["taxids"] == nodes
                assert queries.setdefault(q, (s, t, row["answer"])) == (s, t, row["answer"])
                if row["view"] == "anonymous":
                    assert not trees.train_allowed(row["src"], row["dst"])
                elif row["view"] == "permuted":
                    assert set(row["names"]) == set(actual)
                    assert all(x != y for x, y in zip(row["names"], actual))
                else:
                    assert row["names"] == actual
                if row["view"] == "prior":
                    assert row["fmt"] == "prior" and ncbi.render(row) == ""
                else:
                    assert ncbi.parse(ncbi.render(row), row["fmt"]) == (
                        tuple(row["levels"]),
                        tuple(row["names"]),
                    )
            assert {s for s, _, _ in queries.values()} == {first["s"]}
            lineage = []
            i = nodes[first["s"]]
            while i != root:
                i = parents[i]
                lineage.append(i)
            assert [queries[str(q)][2] for q in range(4)] == ["No", "Yes", "No", "Yes"]
            for _, t, truth in queries.values():
                assert (nodes[t] in lineage) == (truth == "Yes")
    excluded = {next(iter(used))}
    shrunk, audit = ncbi.build(path, 31, excluded)
    assert len(shrunk) == 11 and audit["test_trees"] == 7 and excluded == used


def test_cli_rebuilds_only_public_root_metadata(tmp_path, monkeypatch, capsys):
    import json

    path, *_ = _archive(tmp_path, monkeypatch)
    ncbi.main([str(path)])
    body = capsys.readouterr().out
    manifest = json.loads(body)
    assert len(manifest["roots"]["calibration"]["4"]) == 1
    assert len(manifest["roots"]["test"]["4"]) == 2
    assert "Taxon" not in body and "answer" not in body
    reference = tmp_path / "roots.json"
    reference.write_text(body)
    monkeypatch.setattr(ncbi, "REFERENCE", reference)
    ncbi.main([str(path), "--verify"])
    reference.write_text("{}")
    with pytest.raises(ValueError):
        ncbi.main([str(path), "--verify"])


def test_empty_stratum_never_transfers_evaluation_quota(tmp_path, monkeypatch):
    path, *_ = _archive(tmp_path, monkeypatch)
    catalog, _ = ncbi.build(path, 31, set())
    used = {t["shape"] for t in catalog if t["h"] == 7}
    _, report = ncbi.build(path, 31, used)
    assert report["calibration_trees"] == 4
    assert report["selected"]["7"] == 0
    assert report["test_trees"] == 5
    assert report["counts"]["7"]["excluded"] == 3
