"""Local public-benchmark adapters. Files are never downloaded by this module."""

from collections import defaultdict, deque
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET

from .prompts import XML, digest, request


def closure(edges, start):
    nxt = defaultdict(set)
    for u, v in edges:
        nxt[u].add(v)
    reached = {start}
    queue = deque([start])
    while queue:
        for node in sorted(nxt[queue.popleft()] - reached):
            queue.append(node)
            reached.add(node)
    return reached - {start}


def dag_xml(edges, fmt):
    """Pick one parent per vertex without a query. Encode all remaining edges explicitly."""
    if fmt not in XML:
        raise ValueError("Invalid XML format")
    edges = set(edges)
    if not edges:
        raise ValueError("Empty graph")
    nodes = sorted({v for e in edges for v in e})
    if not all(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]*", v) for v in nodes):
        raise ValueError("Node ID cannot be used as an XML tag")
    if any(u == v or u in closure(edges, v) for u, v in edges):
        raise ValueError("Cycle")
    parent = {}
    for u, v in sorted(edges):
        parent.setdefault(u, v)
    extra = sorted(edges - set(parent.items()))
    named = fmt in ("N", "NH")
    body = ["<forest>"]

    def emit(u, depth):
        pad = "  " * depth if fmt in ("H", "NH") else ""
        opening = f"<{u}>" if named else f'<node id="{u}">'
        closing = f"</{u}>" if named else "</node>"
        body.append(pad + opening)
        for child in nodes:
            if parent.get(child) == u:
                emit(child, depth + 1)
        body.append(pad + closing)

    for root in nodes:
        if root not in parent:
            emit(root, 0)
    body.append("</forest>")
    text = "\n".join(body)
    # Check the serialized KB rather than the in-memory traversal.
    forest = ET.fromstring(text)

    def vertex(el):
        return el.tag if named else el.attrib["id"]

    restored = {(vertex(c), vertex(p)) for p in forest.iter() if p is not forest for c in p}
    refs = [f"{u} -> {v}" for u, v in extra]
    restored.update(tuple(line.split(" -> ")) for line in refs)
    if restored != edges or len(list(forest.iter())) != len(nodes) + 1:
        raise ValueError("DAG XML did not round trip")
    return text + "\nAdditional edges\n" + ("\n".join(refs) or "(none)"), set(parent.items())


def xml_items(panel, block, edges, queries, **meta):
    relation = (
        "X -> Y means X causes Y."
        if panel == "branching_xml"
        else "X -> Y means X is a subclass of Y."
    )
    system = (
        "Each nested node points to its immediate enclosing node. The forest wrapper "
        "is not a node. Include all additional directed edges. "
        + relation
        + " Use a directed path of one or more edges. Reply with exactly Yes or No."
    )
    for fmt in XML:
        body, tree = dag_xml(edges, fmt)
        for i, (s, t) in enumerate(queries):
            truth = t in closure(edges, s)
            q = (
                f"Does {s} cause {t}?"
                if panel == "branching_xml"
                else f"Is {s} a subclass of {t} according to the supplied edges?"
            )
            yield request(
                panel,
                block,
                fmt,
                i,
                system,
                body + "\n" + q,
                "Yes" if truth else "No",
                src=s,
                dst=t,
                kb=digest(body),
                needs_reference=truth and t not in closure(tree, s),
                **meta,
            )


def hibench(records, name):
    system = (
        "List every strict ancestor. Edges point from parent to child. "
        "Reply with a JSON array of distinct integer node IDs."
    )
    for i, r in enumerate(records):
        edge_text = r["edge_presentation"]
        hierarchy = r["hierarchy_presentation"]
        edges = {tuple(re.split(r"\s*->\s*", e.strip())) for e in edge_text.split(",")}
        tree, stack = set(), []
        # Infer indentation columns from the body only. Different branch glyphs and
        # the root's lack of a branch connector must not change the interpretation.
        matches = [
            re.search(r"(\d+)\s*$", line.expandtabs())
            for line in hierarchy.splitlines()
            if line.strip()
        ]
        if not matches or not all(matches):
            raise ValueError("Unexpected HiBench row")
        levels = sorted({m.start() for m in matches[1:]})
        seen = set()
        for match in matches:
            depth = levels.index(match.start()) + 1 if stack else 0
            if depth > len(stack) or match[1] in seen:
                raise ValueError("Invalid HiBench tree")
            if stack:
                tree.add((stack[depth - 1], match[1]))
            stack[depth:] = [match[1]]
            seen.add(match[1])
        if tree != edges:
            raise ValueError("HiBench trees differ")
        q = r["all_ancestor_Q"]
        target = re.search(r"node (\d+)", q)[1]
        answer = sorted(map(int, closure([(v, u) for u, v in edges], target)))
        if answer != sorted(map(int, re.findall(r"\d+", str(r["all_ancestor_A"])))):
            raise ValueError("HiBench key mismatch")
        for fmt, text in [("edge", edge_text), ("hierarchy", hierarchy)]:
            yield request(
                "hibench",
                f"{name}-{i}",
                fmt,
                0,
                system,
                text + "\n" + q,
                answer,
                cluster=digest(edge_text),
            )


def branching(texts):
    """Preserve causal language and literal body duplicates across the eight files."""
    groups = defaultdict(list)
    for text in texts:
        section = text.split("Final graph dict:")[-1]
        rows = re.findall(r"'([^']+?) Does ([^ ]+) cause ([^?]+)\?': '(Yes|No)'", section)
        if not rows:
            raise ValueError("No branching questions")
        for body, s, t, label in rows:
            edges = re.findall(r"(\w+) causes (\w+)\.", body)
            if " ".join(f"{u} causes {v}." for u, v in edges) != body:
                raise ValueError("Unparsed causal statement")
            if s == t or not any(u == s for u, v in edges) or not any(v == t for u, v in edges):
                continue
            if (s, t) in edges or (t, s) in edges:
                continue
            if t not in closure(edges + [(v, u) for u, v in edges], s):
                continue
            if (t in closure(edges, s)) != (label == "Yes"):
                raise ValueError("Branching key mismatch")
            groups[body].append((s, t, label))
    system = (
        "Use directed causal paths. A subject followed by a comma-separated list "
        "causes each listed object. Reply with exactly Yes or No."
    )
    for body, rows in groups.items():
        edges = re.findall(r"(\w+) causes (\w+)\.", body)
        grouped = " ".join(
            u + " causes " + ", ".join(v for _, v in part) + "."
            for u, part in itertools.groupby(edges, key=lambda e: e[0])
        )
        block = digest(body)
        for i, (s, t, label) in enumerate(rows):
            for fmt, text in [("E", body), ("G", grouped)]:
                yield request(
                    "branching",
                    block,
                    fmt,
                    i,
                    system,
                    text + " Does " + s + " cause " + t + "?",
                    label,
                    src=s,
                    dst=t,
                )
        if len(rows) == 2 and rows[0][2] != rows[1][2]:
            yield from xml_items("branching_xml", block, edges, [(s, t) for s, t, _ in rows])


def schema(text, seed, cap=50):
    """Deterministic induced modules around multi-parent nodes, with non-direct positives."""
    data = list(csv.DictReader(io.StringIO(text)))
    ids = {r["id"] for r in data}
    graph = {
        (r["id"], p.strip()) for r in data for p in r["subTypeOf"].split(",") if p.strip() in ids
    }
    adj, parents = defaultdict(set), defaultdict(set)
    for s, t in graph:
        adj[s].add(t)
        adj[t].add(s)
        parents[s].add(t)
    rng = random.Random(seed)
    centers = sorted(s for s in ids if len(parents[s]) >= 2)
    rng.shuffle(centers)
    used = set()
    for center in centers:
        vertices = [center]
        for u in vertices:
            others = sorted(adj[u] - set(vertices))
            rng.shuffle(others)
            vertices.extend(others[: 40 - len(vertices)])
            if len(vertices) == 40:
                break
        module = {e for e in graph if set(e) <= set(vertices)}
        block = digest(sorted(module))
        if block in used:
            continue
        shuffled = sorted(vertices)
        rng.shuffle(shuffled)
        names = {n: f"v{i:02d}" for i, n in enumerate(shuffled)}
        edges = {(names[s], names[t]) for s, t in module}
        # Test alternative checkerboards only after fixing the module and its forest.
        _, tree = dag_xml(edges, "A")
        nodes = sorted(names.values())
        paths = {s: closure(edges, s) for s in nodes}
        positives = {s: paths[s] - {t for u, t in edges if u == s} for s in nodes}
        original = {v: k for k, v in names.items()}
        negatives = {}
        forest = {s: closure(tree, s) for s in nodes}
        for s in nodes:
            full = closure(graph, original[s])
            negatives[s] = {
                t for t in nodes if s != t and t not in paths[s] and original[t] not in full
            }
        options = [
            (a, b, u, v)
            for a, b in itertools.combinations(nodes, 2)
            for u in sorted(positives[a] & negatives[b])
            for v in sorted(positives[b] & negatives[a])
            if u not in forest[a] or v not in forest[b]
        ]
        if not options:
            continue
        a, b, u, v = rng.choice(options)
        queries = [(a, u), (a, v), (b, u), (b, v)]
        rng.shuffle(queries)
        yield from xml_items(
            "schema", block, edges, queries, entities=sorted(digest(x) for x in vertices)
        )
        used.add(block)
        if len(used) >= cap:
            return


def public_items(directory, sources, panel, seed):
    """Read only digest-verified local copies. No executable pickle input."""

    def read(name):
        data = (Path(directory) / name).read_bytes()
        if sha256(data).hexdigest() != sources[name]["sha256"]:
            raise ValueError("Public source checksum mismatch: " + name)
        return data.decode("utf-8")

    if panel == "hibench":
        for name in sorted(sources):
            if name.startswith("normal_"):
                yield from hibench(json.loads(read(name)), name)
    elif panel == "branching":
        yield from branching(read(n) for n in sorted(sources) if n.endswith(".txt"))
    elif panel == "schema":
        yield from schema(read("schema.csv"), seed)
    else:
        raise ValueError("Unknown public source")
