"""Counterexamples for the theory appendix. These fixtures have no inference entry point."""

import re
from collections import defaultdict
from itertools import groupby
from types import SimpleNamespace

from ci_rasp.data import trees
from ci_rasp.formats import FORMATS, parse, render
from . import panels, structures, token_sets, tokens
from .structures import paths, shape_key
from .panels import _stream, _expand, _legal_names
from .tokens import digest_ids
from .models import messages, SETTINGS
from .workflow import Audit as BaseAudit

MAX_NAMES = 64
MAX_STRUCTURES = 32
FIXTURE_SEED = 927151


def _coordinates(meta, side):
    if not side:
        return {}
    width = meta["width"]
    left_width = meta.get("left_width", width)
    start = 2 + (side == "R") * left_width
    result = dict(start=start, other=4 + left_width - start)
    if meta["placement"]:
        result.update(
            inside=meta["placement"]["LR".index(side)] == "B",
            v=start + meta.get("v_at", 11),
            x=start + meta.get("x_at", 1),
        )
    if meta["p"]:
        p = meta["p"]
        result.update(
            u=start + meta.get("u_at", 1 + p),
            v=start + meta.get("v_at", 9 + p),
            x=start + meta.get("x_at", 7 if p == 11 else 23),
        )
    return result


def _questions(block, variants, common):
    defaults = dict(
        selected=False,
        batch=0,
        first="",
        pos="",
        placement="",
        inside=False,
        p=0,
        primary_p=0,
        g="",
        d=0,
        site=0,
        side="",
        width=0,
        start=-1,
        other=-1,
        u=-1,
        v=-1,
        x=-1,
        chosen_side="",
    )
    seen, records = set(), []
    for tree in variants:
        h = tree.levels
        parents = paths(h)
        meta = defaults | common | tree.meta
        meta.update(block=block, variant=tree.variant, levels=list(h), h=max(h), shape=shape_key(h))
        for q in tree.questions:
            s, t = q.s, q.t
            if (tree.variant, q.query) in seen or s == t:
                raise ValueError(f"{block}: duplicate or self query")
            seen.add((tree.variant, q.query))
            # Independent parent-pointer and subtree-interval oracles.
            end = next((j for j in range(t + 1, len(h)) if h[j] <= h[t]), len(h))
            if q.yes != (t in parents[s][:-1]) or q.yes != (t < s < end):
                raise ValueError(f"{block}/{tree.variant}/{q.query}: label mismatch")
            lca = len(set(parents[s]) & set(parents[t]))
            r = h[s] - h[t]
            if q.side and (h[t] != 3 or r != meta["r"] or (not q.yes and lca != 2)):
                raise ValueError(f"{block}: mismatched structural endpoints")
            row = meta | _coordinates(meta, q.side)
            row.update(
                query=q.query,
                kind=q.kind,
                s=s,
                t=t,
                answer="Yes" if q.yes else "No",
                side=q.side,
                r=r,
                src_depth=h[s],
                dst_depth=h[t],
                span=s - t,
                lca=lca,
                dist=h[s] + h[t] - 2 * lca,
            )
            records.append((row, q.formats))
    return records


def assign_records(seed, block, records, choose=None, names=None):
    """The identical candidate stream is used by preparation and the CPU audit."""
    edges = sorted({(row["s"], row["t"]) for row, _ in records})
    size = len(records[0][0]["levels"])
    choice = {}
    if names is None:

        def assign(i):
            # Reserve the final eight of the same 64 attempts on diagnostic
            # layouts for two-digit endpoint names. The remaining slots still
            # sample the full vocabulary. Exact eligibility uses real token IDs.
            aligned = i >= MAX_NAMES - 8 and any(r["kind"] == "balance" for r, _ in records)
            return _legal_names(size, edges, _stream(seed, block, "names", i), equal_width=aligned)

        if choose:
            attempts = set()

            def candidates():
                for i in range(MAX_NAMES):
                    assigned = assign(i)
                    attempts.add(tuple(assigned))
                    yield _expand(records, assigned)

            choice = choose(candidates())[0]
            names = choice["names"]
            if tuple(names) not in attempts:
                raise ValueError("selector returned a name assignment outside the candidate set")
        else:
            names = assign(0)
    result = _expand(records, names)
    if "name_choice" in choice:
        for row in result:
            row["name_choice"] = choice["name_choice"]
    return result


def _commit(seed, block, variants, excluded, common, *, choose=None, names=None):
    records = _questions(block, variants, common)
    keys = {row["shape"] for row, _ in records}
    if keys & excluded:
        raise ValueError(f"{block}: shape overlap")
    result = assign_records(seed, block, records, choose, names)
    names = result[0]["names"]
    for tree in variants:
        view = SimpleNamespace(levels=tree.levels, names=names)
        for fmt in FORMATS:
            if parse(render(view, fmt), fmt) != (tree.levels, tuple(names)):
                raise ValueError(f"{block}/{tree.variant}: {fmt} round trip failed")
    excluded.update(keys)
    return result


def _schedule(panel, compact, rng):
    """Lock the diagnostic subsample and balanced p/side cells before naming."""
    if compact:
        return [(rng.choice((1, 11)) if panel == "six" else 0, rng.choice("LR"))]
    if panel == "challenge":
        cells = [(0, s) for s in "LR" for _ in range(6)]
    elif panel == "four":
        cells = [(0, s) for s in "LR" for _ in range(6)] + [(0, "")] * 28
    else:
        cells = [(p, side) for p in (1, 11) for side in (["L", "R"] * 3 + [""] * 14)]
    rng.shuffle(cells)
    return cells


def _structures(seed, split, panel, r, compact, excluded, choose):
    prefix = f"{split}-{panel}-r{r}"
    rng = _stream(seed, prefix, "tree")
    schedule = _schedule(panel, compact, _stream(seed, prefix, "cells"))
    if panel == "four":
        pool = structures.four_pool(r)
    elif panel == "six":
        pool = structures.six_pool()
    else:
        pool = structures.challenge_pool()
    rng.shuffle(pool)
    layouts = defaultdict(int)
    for i, (p, side) in enumerate(schedule):
        layout = layouts[p, bool(side)]
        layouts[p, bool(side)] += 1
        block = f"{prefix}-{i:02d}"
        for _ in range(MAX_STRUCTURES):
            if not pool:
                raise RuntimeError(f"{block}: skeleton candidate pool exhausted")
            # Draw diagnostic slots from the conditional pool without
            # consuming ordinary candidates that cannot support X.
            index = -1
            if panel == "six" and side:
                index = next(
                    (j for j in reversed(range(len(pool))) if structures.x_eligible(pool[j])), None
                )
                if index is None:
                    raise RuntimeError(f"{block}: no X-eligible filling pairs remain")
            candidate = pool.pop(index)
            if panel == "four":
                variants = tuple(structures.four(r, candidate, side, layout=layout))
            elif panel == "six":
                oriented = structures.orient(candidate, side, rng)
                variants = tuple(structures.six(r, oriented, p, side, layout=layout))
            else:
                variants = tuple(structures.challenge(r, candidate, side, layout=layout))
            if all(shape_key(tree.levels) not in excluded for tree in variants):
                break
        else:
            raise RuntimeError(f"{block}: no legal skeleton within {MAX_STRUCTURES} proposals")
        common = dict(
            split=split, panel=panel, r=r, primary_p=p, selected=bool(side), chosen_side=side
        )
        yield from _commit(
            seed,
            block,
            variants,
            excluded,
            common,
            choose=choose if panel != "challenge" else None,
        )


def generate(seed, calibration, excluded, *, choose=None, small=False):
    yield from panels.generate(seed, calibration, excluded, small=small)
    split = "calibration" if calibration else "test"
    compact = calibration or small
    for panel in ("four", "six", "challenge"):
        for r in (1, 2, 3):
            yield from _structures(seed, split, panel, r, compact, excluded, choose)


def records(block):
    """Undo only the initial name assignment, keeping all tree and query slots."""
    skip = {"fmt", "src", "dst", "names", "name_choice"}
    out = []
    for _, group in groupby(block, key=lambda r: (r["variant"], r["query"])):
        items = list(group)
        out.append(
            ({k: v for k, v in items[0].items() if k not in skip}, tuple(r["fmt"] for r in items))
        )
    return out


def reassign(block, choose):
    return assign_records(FIXTURE_SEED, block[0]["block"], records(block), choose)


def _audit_events(row, body, ids, offsets, base, out):
    """Measure XML module projections and U/V closing runs using true token spans."""
    fmt = row["fmt"]
    if fmt == "MD":
        return
    if fmt in ("A", "N", "H", "NH"):
        events = list(re.finditer(r"[^\n]+\n", body))
        opens = [i for i, m in enumerate(events) if not m[0].lstrip().startswith("</")]
    else:
        events = list(re.finditer(r"[{}]", body))
        opens = [i for i, m in enumerate(events) if m[0] == "{"]

    def interval(i, j):
        return offsets.span(base + events[i].start(), base + events[j - 1].end())

    def projection(i, j, radius=0):
        a, b = interval(i, j)
        left, right = max(0, a - radius), min(len(ids), b + radius)
        return [a, b, left, right, digest_ids(ids[left:right])]

    if row["panel"] == "six":
        for name, next_node in (("u", row["v"]), ("v", row["v"] + 7)):
            first, stop = opens[next_node - 1] + 1, opens[next_node]
            a, b = interval(first, stop)
            out[name + "_tail"] = [a, b]
            out[name + "_tail_tokens"] = b - a
            out[name + "_tail_distance"] = out["b_s"][0] - b
    if fmt != "A":
        return
    start, other = opens[row["start"]], opens[row["other"]]
    access = dict(opposite=projection(other, other + 2 * row.get("other_width", row["width"])))
    if row["panel"] == "six":
        u, v = opens[row["u"]], opens[row["v"]]
        access.update(
            p=row["p"],
            marker=projection(start + 1, start + 3),
            u=projection(u, v, 6),
            v=projection(v, opens[row["v"] + 7], 6),
        )
    elif row["panel"] == "four":
        access["offset"] = projection(start + 21, start + 22)
        at = row.get("offset_at", 21)
        access["actual_offset"] = projection(start + at, start + at + 1)
    out["projections"] = access


def encode(tok, msg, body, row, opts, **kwargs):
    ids, info = tokens.encode(tok, msg, body, row, opts, **kwargs)
    text, _, offsets = tokens._sequence(tok, msg, opts)
    base = tokens._locations(text, body, row["src"], row["dst"])[0]
    info["_ids"] = ids
    _audit_events(row, body, ids, offsets, base, info)
    return ids, info


class Audit(BaseAudit):
    query_widths = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_widths = {}

    def width_ok(self, rows):
        """Screen necessary slot widths using each native question template."""
        from .tokens import _locations, _sequence

        base = next(r for r in rows if r["fmt"] == "A")

        def width(setting, key, name):
            idx = (setting, key, name)
            if idx not in self.query_widths:
                s = SETTINGS[setting]
                r = dict(base)
                r[key] = name
                msg, body = messages(r)
                text, _, offsets = _sequence(self.tokenizers[s.key], msg, s.template)
                _, _, qs, qt = _locations(text, body, r["src"], r["dst"])
                a = qs if key == "src" else qt
                i, j = offsets.span(a, a + len(name), name=True)
                self.query_widths[idx] = j - i
            return self.query_widths[idx]

        widths = {}
        for r in rows:
            if r["fmt"] != "A" or r["kind"] not in ("anchor", "balance"):
                continue
            for setting in ("gemma26-on", "granite8-on"):
                for key in ("src", "dst"):
                    w = width(setting, key, r[key])
                    if widths.setdefault((setting, r["variant"], key), w) != w:
                        return False
        return True

    def choose(self, candidates):
        from .token_sets import choose

        return choose(candidates, lambda r, s: self.one(r, s, True), self.width_ok)

    def block(self, items, settings):
        result = []
        for row in items:
            for s in settings:
                msg, body = messages(row)
                r = dict(row, setting=s.name)
                _, info = encode(self.tokenizers[s.key], msg, body, r, s.template)
                result.append(r | info)
        return token_sets.annotate(result)
