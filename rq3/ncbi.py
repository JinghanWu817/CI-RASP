"""Rebuild the RQ3 B1 external panel from an NCBI Taxonomy legacy monthly archive.

python -m rq3.ncbi ZIP [--verify] reconstructs the reference root list. No
study seed, tokenizer, checkpoint, or model answers enter this reconstruction.
Source: NCBI Taxonomy, National Library of Medicine, Schoch et al. (2020),
https://doi.org/10.1093/database/baaa062. Only root IDs and hashes are shipped.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from types import SimpleNamespace
from zipfile import ZipFile

from ci_rasp import formats
from ci_rasp.data import trees

from .tree_core import excluded_shape, paths, shape_key

SNAPSHOT = "taxdmp_2026-12-01.zip"
URL = f"https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/{SNAPSHOT}"
SHA256 = {
    SNAPSHOT: "1efbd2880906ec84aa120f803b381be4dbd310ffffaa6935c63f9d4e80df5d53",
    "nodes.dmp": "a9282821d650980ca77db456f9c5039eb6cb6530404c21b8203e0d2c0a7fa3e0",
    "names.dmp": "32905dd3ba47a9b9dcb0d2a731ef8653832bc8a6a7f95f21028d00d723488fd1",
}
VERSION = "rq3/b1/ncbi/v1"
REFERENCE = Path(__file__).with_name("ncbi_roots.json")
QUOTAS = {4: 50, 5: 35, 6: 12, 7: 3}
VIEWS = ("anonymous", "scientific", "permuted", "prior")
MAX_NAMES = 64


def encode_name(name):
    """Escape every non-alphanumeric UTF-8 byte except ordinary ASCII spaces."""
    if not name:
        raise ValueError("Missing scientific name")
    return "n_" + "".join(
        chr(b) if b < 128 and chr(b).isalnum() else "_" if b == 32 else f".{b:02X}"
        for b in name.encode("utf-8")
    )


@lru_cache(maxsize=8192)
def decode_name(label):
    if not re.fullmatch(r"n_(?:[A-Za-z0-9_]|\.[A-F0-9]{2})+", label):
        raise ValueError("Malformed scientific label")
    raw = label[2:].replace("_", " ").encode("ascii")
    name = re.sub(rb"\.([A-F0-9]{2})", lambda m: bytes([int(m[1], 16)]), raw).decode("utf-8")
    if encode_name(name) != label:
        raise ValueError("Noncanonical scientific label")
    return name


def render(row):
    """Use the frozen grammar through temporary, position-indexed placeholders."""
    fmt = row["fmt"]
    if fmt == "prior":
        return ""
    names = row["names"]
    if len(set(names)) != len(names) or len(names) > len(trees.NAMES):
        raise ValueError("Duplicate names or too many nodes")
    for label in names:
        if label not in formats.NAME:
            decode_name(label)
    view = SimpleNamespace(levels=row["levels"], names=trees.NAMES[: len(names)])
    # One pass. E.g. v100 embedded in a scientific label is never substituted again.
    return re.sub(r"v([0-9]+)", lambda m: names[int(m[1])], formats.render(view, fmt))


def parse(body, fmt):
    """Reverse the adapter, using the independent frozen XML, JSON and MD readers."""
    lookup = {}

    def slot(match):
        label = match[0]
        if label not in lookup:
            if len(lookup) == len(trees.NAMES):
                raise ValueError("Too many nodes")
            lookup[label] = trees.NAMES[len(lookup)]
        return lookup[label]

    plain = re.sub(r"n_[A-Za-z0-9_.]+|v[0-9]+", slot, body)
    levels, ids = formats.parse(plain, fmt)
    names = tuple(lookup)
    if (
        ids != trees.NAMES[: len(names)]
        or render(dict(levels=levels, names=names, fmt=fmt)) != body
    ):
        raise ValueError("Noncanonical tree")
    return levels, names


def _key(*parts):
    return hashlib.sha256("/".join(map(str, (VERSION, *parts))).encode("ascii")).digest()


def _checked_lines(archive, filename):
    digest = hashlib.sha256()
    with archive.open(filename) as stream:
        for line in stream:
            digest.update(line)
            yield line
    if digest.hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}")


def _candidates(archive, counts):
    """Cut complete branches bottom-up. Do not drop nodes based on name or rank."""
    parent, children = {}, defaultdict(list)
    for line in _checked_lines(archive, "nodes.dmp"):
        taxid, direct, _ = line.split(b"\t|\t", 2)
        i, p = int(taxid), int(direct)
        if i in parent or (i == p) != (i == 1):
            raise ValueError("Duplicate TaxID or incorrect root")
        parent[i] = p
        if i != 1:
            children[p].append(i)

    roots = []

    def visit(i):
        n, height, largest = 1, 1, 0
        for j in children[i]:
            size, h = visit(j) if j in children else (1, 1)
            n += size
            height = max(height, h + 1)
            largest = max(largest, size)
        if 35 <= n <= 45 and largest < 35 and height in QUOTAS:
            roots.append((i, height))
        return n, height

    total, full_height = visit(1)
    if parent.get(1) != 1 or total != len(parent):
        raise ValueError("Taxonomy contains missing parents or disconnected nodes")

    def preorder(i, depth):
        yield i, depth
        for j in sorted(children.get(i, ()), key=lambda child: _key("siblings", i, child)):
            yield from preorder(j, depth + 1)

    branches, wanted = [], set()
    for root, h in roots:
        stat = counts[str(h)]
        stat["complete"] += 1
        taxids, levels = zip(*preorder(root, 1))
        # Existence of the quartet for some sibling order vs. this one.
        # A true target needs two internal children and a preceding internal peer.
        internal = [(i, d) for i, d in zip(taxids, levels) if i in children]
        peers = Counter(d for _, d in internal)
        forks = [
            (k, d)
            for k, (i, d) in enumerate(internal)
            if peers[d] > 1 and sum(j in children for j in children[i]) >= 2
        ]
        if not forks:
            continue
        stat["structural"] += 1
        ordered = any(any(x == d for _, x in internal[:k]) for k, d in forks)
        if not wanted.isdisjoint(taxids):
            raise ValueError("Overlapping complete subtrees")
        wanted.update(taxids)
        branches.append(
            dict(
                root_taxid=root,
                parent_taxid=parent[root],
                h=h,
                ordered=ordered,
                levels=list(levels),
                taxids=list(taxids),
                parents=[parent[i] for i in taxids],
                shape=shape_key(levels),
            )
        )

    # Keep only needed labels. Check coverage on the full current TaxID domain.
    present = bytearray(max(parent) + 1)
    names = {}
    for line in _checked_lines(archive, "names.dmp"):
        if not line.endswith(b"\t|\tscientific name\t|\n"):
            continue
        taxid, text, _ = line.split(b"\t|\t", 2)
        i = int(taxid)
        if i not in parent or present[i] or not text:
            raise ValueError("Unknown TaxID, duplicate or missing scientific name")
        present[i] = 1
        if i in wanted:
            names[i] = text.decode("utf-8")
    if sum(present) != total:
        raise ValueError("Missing scientific name")
    for branch in branches:
        branch["labels"] = [names[i] for i in branch["taxids"]]
    return branches, total, full_height


def _assign(tree, stat):
    """Use one fixed sibling ordering and the first qualifying full name draw."""
    root, levels = tree["root_taxid"], tree["levels"]
    for attempt in range(1, MAX_NAMES + 1):
        stat["attempts"] += 1
        names = Random(_key("names", root, attempt)).sample(trees.NAMES, len(levels))
        if next(trees.four_targets(levels, names, training=False), None) is not None:
            stat["first_draw"] += int(attempt == 1)
            stat["held_out"] += 1
            tree.update(anonymous=names, accepted_attempt=attempt)
            return True
    return False


def _select(path, excluded):
    fields = (
        "complete",
        "structural",
        "homonyms",
        "unique_names",
        "ordered",
        "excluded",
        "without_holdout",
        "attempts",
        "first_draw",
        "held_out",
        "deduplicated",
        "calibration",
        "available",
        "selected",
    )
    counts = {str(h): dict.fromkeys(fields, 0) for h in QUOTAS}
    with Path(path).expanduser().open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256[SNAPSHOT]:
            raise ValueError(f"SHA-256 mismatch for {SNAPSHOT}")
        with ZipFile(source) as archive:
            branches, total, full_height = _candidates(archive, counts)

    eligible = {h: {} for h in QUOTAS}
    unconstrained = set()
    for branch in sorted(branches, key=lambda t: _key("deduplicate", t["root_taxid"])):
        h, shape = branch["h"], branch["shape"]
        stat = counts[str(h)]
        if len(set(branch["labels"])) != len(branch["taxids"]):
            stat["homonyms"] += 1
            continue
        stat["unique_names"] += 1
        if not branch.pop("ordered"):
            continue
        stat["ordered"] += 1
        if excluded_shape(shape, excluded):
            stat["excluded"] += 1
            continue
        if shape not in unconstrained:
            stat["without_holdout"] += 1
            unconstrained.add(shape)
        if _assign(branch, stat):
            eligible[h].setdefault(shape, branch)

    # Reserve one per height first. A completely missing height can only
    # transfer a technical calibration slot, never an evaluation slot.
    ranked = sorted(
        (t for pool in eligible.values() for t in pool.values()),
        key=lambda t: _key("calibration", t["root_taxid"]),
    )
    if len(ranked) < len(QUOTAS):
        raise ValueError("Fewer than four independent NCBI calibration trees")
    reserved = {}
    for t in ranked:
        reserved.setdefault(t["h"], t["shape"])
    calibration = set(reserved.values())
    for t in ranked:
        if len(calibration) == len(QUOTAS):
            break
        calibration.add(t["shape"])

    selected = [dict(t, split="calibration") for t in ranked if t["shape"] in calibration]
    for h, target in QUOTAS.items():
        pool = [t for k, t in eligible[h].items() if k not in calibration]
        pool.sort(key=lambda t: _key("test", t["root_taxid"]))
        selected.extend(dict(t, split="test") for t in pool[:target])
        counts[str(h)].update(
            deduplicated=len(eligible[h]),
            calibration=len(eligible[h]) - len(pool),
            available=len(pool),
            selected=min(target, len(pool)),
        )
    roots = {
        split: {
            str(h): [t["root_taxid"] for t in selected if t["split"] == split and t["h"] == h]
            for h in QUOTAS
        }
        for split in ("calibration", "test")
    }
    manifest = dict(
        version=VERSION,
        snapshot=SNAPSHOT,
        url=URL,
        sha256=SHA256,
        quotas={str(h): n for h, n in QUOTAS.items()},
        roots=roots,
    )
    selected_counts = {str(h): counts[str(h)]["selected"] for h in QUOTAS}
    parents = Counter(t["parent_taxid"] for t in selected if t["split"] == "test")
    return selected, dict(
        manifest=manifest,
        source_nodes=total,
        source_height=full_height,
        counts=counts,
        selected=selected_counts,
        test_trees=sum(selected_counts.values()),
        calibration_trees=len(QUOTAS),
        distinct_parents=len(parents),
        max_per_parent=max(parents.values(), default=0),
        direct_parent_counts={str(k): v for k, v in sorted(parents.items())},
    )


def _permutation(t, seed):
    """Pair neighboring name lengths per depth, with a final triple if odd.

    Merge singleton depths into the nearest group by depth then length.
    Rotate each group by a nonzero offset, independently of all endpoints.
    """
    lengths = [len(x) for x in t["labels"]]
    levels = t["levels"]
    rng = Random(_key("permutation", seed, t["root_taxid"]))
    groups, singles = [], []
    for d in range(1, t["h"] + 1):
        chunk = [i for i, depth in enumerate(levels) if depth == d]
        rng.shuffle(chunk)
        chunk.sort(key=lengths.__getitem__)
        if len(chunk) == 1:
            singles.extend(chunk)
            continue
        while len(chunk) > 3:
            groups.append(chunk[:2])
            chunk = chunk[2:]
        groups.append(chunk)
    for i in singles:

        def distance(group):
            return min((abs(levels[i] - levels[j]), abs(lengths[i] - lengths[j])) for j in group)

        min(groups, key=distance).append(i)
    permutation = list(range(len(levels)))
    for group in groups:
        delta = rng.randrange(1, len(group))
        for i, j in enumerate(group):
            permutation[j] = group[(i + delta) % len(group)]
    return permutation


def _bind(t, seed):
    """Bind all views before drawing one uniformly random held-out quartet."""
    root, levels, ids = t["root_taxid"], t["levels"], t["taxids"]
    parent = dict(zip(ids, t.pop("parents"), strict=True))
    for i, path in enumerate(paths(levels)):
        if i and parent[ids[i]] != ids[path[-2]]:
            raise ValueError("Preorder changed an original TaxID edge")

    # The frozen split uses pairwise XOR. A whole-tree XOR changes the displayed
    # IDs across seeds, preserving the first eligible draw and all legal options.
    delta = Random(_key("xor", seed, root)).randrange(128)
    anonymous = [trees.ALPHABET[trees.PI[n] ^ delta] for n in t.pop("anonymous")]
    perm = _permutation(t, seed)
    scientific = [encode_name(x) for x in t.pop("labels")]
    views = dict(
        anonymous=anonymous, scientific=scientific, permuted=[scientific[i] for i in perm]
    )
    for names in views.values():
        for fmt in formats.FORMATS:
            body = render(dict(levels=levels, names=names, fmt=fmt))
            if parse(body, fmt) != (tuple(levels), tuple(names)):
                raise ValueError(f"NCBI root {root} failed {fmt} round trip")
    options = list(trees.four_targets(levels, anonymous, training=False))
    s, targets = Random(_key("query", seed, root)).choice(options)
    lineage = set()
    current = ids[s]
    while current != root:
        current = parent[current]
        lineage.add(current)
    if [ids[i] in lineage for i in targets] != [False, True, False, True]:
        raise ValueError("Incorrect answers on original TaxID parent chain")
    return dict(t, views=views, permutation=perm, s=s, targets=list(targets))


def build(path, seed, excluded):
    """Check the ZIP, select both splits and commit their shapes atomically."""
    if type(seed) is not int or seed < 0 or not isinstance(excluded, set):
        raise ValueError("Expected a nonnegative seed and a mutable shape exclusion set")
    selected, report = _select(path, excluded)
    catalog = [_bind(t, seed) for t in selected]
    report["matches_reference"] = report["manifest"] == json.loads(REFERENCE.read_text())
    report["permutation"] = {}
    for split in ("calibration", "test"):
        stats = Counter(nodes=0, moved=0, same_depth=0, absolute_character_change=0)
        for t in catalog:
            if t["split"] != split:
                continue
            lengths = [len(decode_name(x)) for x in t["views"]["scientific"]]
            for i, j in enumerate(t["permutation"]):
                stats["nodes"] += 1
                stats["moved"] += i != j
                stats["same_depth"] += t["levels"][i] == t["levels"][j]
                stats["absolute_character_change"] += abs(lengths[i] - lengths[j])
        report["permutation"][split] = dict(stats)
    excluded.update(t["shape"] for t in catalog)
    return catalog, report


def generate(catalog, calibration):
    """Emit 3 × 4 × 8 matched prompt rows and 4 no-tree priors per root."""
    split = "calibration" if calibration else "test"
    for tree in catalog:
        if tree["split"] != split:
            continue
        meta = {
            k: tree[k]
            for k in (
                "split",
                "root_taxid",
                "parent_taxid",
                "taxids",
                "levels",
                "h",
                "shape",
                "accepted_attempt",
            )
        }
        meta.update(panel="ncbi", kind="ncbi", block=f"{split}-ncbi-{tree['root_taxid']}", side="")
        s, levels = tree["s"], tree["levels"]
        ancestors = paths(levels)
        for view in VIEWS:
            prior = view == "prior"
            names = tree["views"]["scientific" if prior else view]
            for q, t in enumerate(tree["targets"]):
                lca = len(set(ancestors[s]) & set(ancestors[t]))
                question = dict(
                    meta,
                    view=view,
                    variant=view,
                    names=names,
                    s=s,
                    t=t,
                    src=names[s],
                    dst=names[t],
                    query=str(q),
                    answer="Yes" if q % 2 else "No",
                    span=s - t,
                    lca=lca,
                    r=levels[s] - levels[t],
                    src_depth=levels[s],
                    dst_depth=levels[t],
                    dist=levels[s] + levels[t] - 2 * lca,
                )
                for fmt in ("prior",) if prior else formats.FORMATS:
                    yield dict(question, fmt=fmt)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reconstruct the public B1 reference root list")
    parser.add_argument("zip", type=Path)
    parser.add_argument("--verify", action="store_true", help="Check the packaged reference list")
    args = parser.parse_args(argv)
    _, report = _select(args.zip, set())
    if args.verify:
        if json.loads(REFERENCE.read_text()) != report["manifest"]:
            raise ValueError("Reference root reconstruction failed")
        print(
            f"Verified {report['calibration_trees']} calibration and {report['test_trees']} test roots"
        )
    else:
        print(json.dumps(report["manifest"], indent=2))


if __name__ == "__main__":
    main()
