"""Pre-answer token audit. Token and character intervals are zero-based, half-open.

Call encode for every setting independently, then annotate all rows of the same
skeleton together. Only the temporary _ids vectors are removed by annotate.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import zlib
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace

from ci_rasp.formats import NAMES, render


__all__ = [
    "annotate",
    "digest_ids",
    "verify_input",
    "visibility",
    "encode",
    "calibrate",
    "unpack_marks",
    "SuffixDictionary",
]


def _dump(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def digest_ids(ids):
    """Server digest convention: SHA-256 over compact UTF-8 JSON integer array."""
    return hashlib.sha256(_dump(ids)).hexdigest()


def verify_input(row, *, ids=None, sha256=None, length=None):
    """A count alone cannot certify token identity. Validate every supplied field."""
    if ids is None and (sha256 is None or length is None):
        raise ValueError("Require actual input IDs or their digest and count")
    if ids is not None and (len(ids) != row["L"] or digest_ids(ids) != row["ids_sha256"]):
        raise ValueError("Server input IDs disagree with local template")
    if length is not None and length != row["L"]:
        raise ValueError("Server input count mismatch")
    if sha256 is not None and sha256 != row["ids_sha256"]:
        raise ValueError("Server input digest mismatch")
    return True


def _sequence(tokenizer, messages, kwargs):
    # Chat template may contain the BOS or assistant prefix itself.
    if getattr(tokenizer, "is_fast", True) is False:
        raise ValueError("Reliable fast tokenizer offsets required")
    opts = dict(add_generation_prompt=True, **kwargs)
    text = tokenizer.apply_chat_template(messages, tokenize=False, **opts)
    direct = tokenizer.apply_chat_template(messages, tokenize=True, **opts)
    if isinstance(direct, Mapping):
        direct = direct["input_ids"]
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if ids != list(direct) or not ids:
        raise ValueError("Template token IDs disagree with offset encoding")
    offsets = enc["offset_mapping"]
    if len(offsets) != len(ids):
        raise ValueError("Missing token offsets")
    # Byte offsets including multibyte fragments are mapped to *all* touched
    # characters. Ambiguous offsets must be declared by the tokenizer adapter.
    size = max(end for _, end in offsets)
    byte_offsets = getattr(tokenizer, "offset_unit", None) == "byte" or size > len(text)
    if byte_offsets:
        edges = [0]
        for c in text:
            edges.append(edges[-1] + len(c.encode()))
        if size > edges[-1]:
            raise ValueError("Byte offset beyond template")
        offsets = [(bisect_right(edges, a) - 1, bisect_left(edges, b)) for a, b in offsets]
    return text, ids, _Offsets(offsets, len(text))


class _Offsets:
    """Fast interval lookups; preserve indices occupied by zero-width special IDs."""

    def __init__(self, offsets, size):
        self.offsets = offsets
        self.starts, self.ends, self.indices = [], [], []
        for i, (a, b) in enumerate(offsets):
            if a == b:
                continue
            if not (0 <= a < b <= size) or (
                self.starts and (a < self.starts[-1] or b < self.ends[-1])
            ):
                raise ValueError("Nonmonotone or invalid offset")
            self.starts.append(a)
            self.ends.append(b)
            self.indices.append(i)

    def span(self, start, stop, *, name=False):
        lo = bisect_right(self.ends, start)
        hi = bisect_left(self.starts, stop)
        if hi <= lo:
            raise ValueError("No token at requested character span")
        if name:
            edge = start
            for i in range(lo, hi):
                if self.starts[i] > edge:
                    raise ValueError("Incomplete name offsets")
                edge = self.ends[i]
            if edge < stop:
                raise ValueError("Incomplete name offsets")
        return [self.indices[lo], self.indices[hi - 1] + 1]

    def mark(self, ids, start, stop):
        a, b = self.span(start, stop, name=True)
        pieces = [[i - start, j - start] for i, j in self.offsets[a:b]]
        return dict(
            chars=[start, stop],
            tokens=[a, b],
            ids=ids[a:b],
            pieces=pieces,
            glue=[pieces[0][0] < 0, pieces[-1][1] > stop - start],
        )


def _locations(text, body, src, dst):
    # Bound the search to the two exact template slots. No global name search.
    prefix = "Concept tree\n"
    question = "Question\nStarting at "
    middle = " and moving up one or more parent links, can you reach "
    content = prefix + body + "\n" + question + src + middle + dst + "?\nAnswer Yes or No."
    if text.count(content) != 1:
        raise ValueError("Chat template changed or repeated the body/question")
    base = text.index(content) + len(prefix)
    iq = base + len(body) + 1
    qs = iq + len(question)
    return base, iq, qs, qs + len(src) + len(middle)


_NAME = r"(?:v[0-9]{2,3}|n_[A-Za-z0-9_.]+)"
_OPEN = re.compile(r'(?<=[<" ])' + _NAME + r'(?=[>"\n])')
_CLOSE = re.compile(r"</(" + _NAME + r")>")


def _opens(body):
    return list(_OPEN.finditer(body))


def _boundary(levels, i, fmt):
    """Boundary *types* in the three line-oriented G.8 formats."""
    d = levels[i]
    prev = levels[i - 1] if i else 0
    after = levels[i + 1] if i + 1 < len(levels) else 0
    if fmt == "MD":
        return d, prev, after
    # After closing a sibling subtree H always has a close at depth d.
    # JI always has either a parent array opener or the preceding sibling's
    # closing brace/comma, then an opening brace and an id line.
    return d, min(d, prev), d + 1 if after > d else 0


def _contexts(fmt):
    # One valid representative for each first/parent/sibling and successor type.
    # Exclude a singleton root, which cannot occur in a legal two-name question.
    for d in range(1, 9):
        for prev in [0] if d == 1 else range(d - 1, 9 if fmt == "MD" else d + 1):
            successors = [0, *range(2, min(8, d + 1) + 1)] if fmt == "MD" else [0, d + 1]
            for after in successors:
                if after > 8 or (d == 1 and not after):
                    continue
                yield [*range(1, prev + 1), d] + ([after] if after else []), prev


@dataclass
class SuffixDictionary:
    """Possible (name, depth) labels, independent of evaluated tree frequencies."""

    fmt: str
    tokenizer: object
    kwargs: dict
    labels: dict = field(default_factory=lambda: defaultdict(set))
    contexts: dict = field(default_factory=dict)

    def lookup(self, levels, index, name, ids, mark):
        a, b = mark["tokens"]
        label = name, levels[index]
        context = self.contexts.get((name, _boundary(levels, index, self.fmt)))
        if context is None:
            return None
        suffix, pieces = context
        if pieces != mark["pieces"] or tuple(ids[b - len(suffix) : b]) != suffix:
            return None
        for k in range(b - a, 9):
            possible = self.labels.get(tuple(ids[b - k : b]), set())
            if label not in possible:
                return None
            if possible == {label}:
                # A suffix reaching an arbitrary neighbouring name has not
                # been exhaustively enumerated, even if unique in this sample.
                return k if k <= len(suffix) else None
        return 9  # right-censored: no identifying suffix up through width 8


def calibrate(tokenizer, fmt, prompt, kwargs):
    """Build the deterministic G.8 reference using full-template tokenization.

    Only adjacent *types* are enumerated. Do not infer unique depths from an
    arbitrary neighbouring name, an unobserved segmentation or a novel context.
    """
    if fmt not in {"H", "MD", "JI"}:
        raise ValueError("G.8 line dictionary is defined for H, MD and JI")
    table = SuffixDictionary(fmt, tokenizer, dict(kwargs))
    for levels, index in _contexts(fmt):
        boundary = _boundary(levels, index, fmt)
        for offset in range(len(NAMES)):
            names = [NAMES[(offset + j - index) % len(NAMES)] for j in range(len(levels))]
            body = render(SimpleNamespace(levels=levels, names=names), fmt)
            src, dst = names[-1], names[0]
            user = prompt["user"].format(body=body, src=src, dst=dst)
            messages = [
                dict(role="system", content=prompt["system"]),
                dict(role="user", content=user),
            ]
            text, ids, offsets = _sequence(tokenizer, messages, kwargs)
            start = _locations(text, body, src, dst)[0]
            matches = _opens(body)
            m = matches[index]
            mark = offsets.mark(ids, start + m.start(), start + m.end())
            end = mark["tokens"][1]
            # Include collisions even when only a fragment of a longer name
            # occurs in the suffix. Covering the name is a separate requirement.
            for k in range(1, min(end, 8) + 1):
                table.labels[tuple(ids[end - k : end])].add((m[0], levels[index]))
            left = start + matches[index - 1].end() if index else 0
            right = start + (matches[index + 1].start() if index + 1 < len(matches) else len(body))
            if offsets.offsets[end - 1][1] > right:
                continue
            first = max(end - 8, 0)
            while first < end and offsets.offsets[first][0] < left:
                first += 1
            if first != end:
                table.contexts[m[0], boundary] = tuple(ids[first:end]), mark["pieces"]
    return table


def visibility(span, length, width, *, visible=None):
    """Model-specific masks may supply visible(u, i) in place of ordinary SWA."""
    u = length - 1
    flags = [visible(u, i) if visible else 0 <= u - i < width for i in range(*span)]
    return "full" if all(flags) else "partial" if any(flags) else "none"


def unpack_marks(row):
    """Per-name opening, named closing, line and query marks in full prompt coordinates.

    'pieces' gives untrimmed character intervals relative to the name's start.
    'glue' indicates a token crossing the left/right character boundary.
    """
    return json.loads(zlib.decompress(base64.b85decode(row["marks"])))


def _diff(a, b):
    if len(a["_ids"]) != len(b["_ids"]):
        return None
    return [i for i, (x, y) in enumerate(zip(a["_ids"], b["_ids"])) if x != y]


def _paired(rows):
    flips = [r for r in rows if r["kind"] in ("anchor", "tree")]
    if (
        len(flips) != 2
        or len({(r["src"], r["dst"]) for r in flips}) != 1
        or ({r["answer"] for r in flips} != {"Yes", "No"})
    ):
        return
    changes = _diff(*flips)
    for r in flips:
        r["equal_length"] = changes is not None
        if changes:
            r["rho"] = r["L"] - 1 - max(changes)
            if r["window_width"]:
                layers = 5 if r["setting"].startswith("gemma") else 3
                r["within_local_cone"] = r["rho"] <= layers * (r["window_width"] - 1)


def annotate(rows):
    paired = defaultdict(list)
    for r in rows:
        if r["panel"] == "paired":
            paired[r["setting"], r["block"], r["fmt"]].append(r)
    for items in paired.values():
        _paired(items)
        for row in items:
            row.pop("_ids", None)
    return rows


def encode(
    tokenizer, messages, body, row, kwargs, *, dictionary=None, match_only=False, visible=None
):
    """Return exact local input IDs and mergeable audit fields; never read completions."""
    text, ids, offsets = _sequence(tokenizer, messages, kwargs)
    src, dst = row["src"], row["dst"]
    if row["fmt"] == "prior":
        from .models import prior_question

        prompt = prior_question(src, dst)
        if body or text.count(prompt) != 1 or src == dst:
            raise ValueError("Invalid prior-only template")
        start = text.index(prompt)
        # Delimit exact slots even for nested names or a name containing v00.
        q_t = start + prompt.index("[") + 1
        q_s = start + prompt.rindex("[") + 1
        return ids, dict(
            L=len(ids),
            ids_sha256=digest_ids(ids),
            q_s=offsets.span(q_s, q_s + len(src), name=True),
            q_t=offsets.span(q_t, q_t + len(dst), name=True),
            distance=None,
        )
    base, iq, qs, qt = _locations(text, body, src, dst)
    fmt = row["fmt"]
    matches = _opens(body)
    names = [m[0] for m in matches]
    if names != list(row["names"]) or len(set(names)) != len(names) or src == dst:
        raise ValueError("Rendered slots disagree with tree")
    if dictionary is not None and (
        dictionary.tokenizer is not tokenizer
        or dictionary.fmt != fmt
        or dictionary.kwargs != kwargs
    ):
        raise ValueError("Foreign suffix dictionary")
    marks = {}
    for key, name in (("s", src), ("t", dst)):
        m = matches[names.index(name)]
        marks["b_" + key] = offsets.mark(ids, base + m.start(), base + m.end())
        i = qs if key == "s" else qt
        marks["q_" + key] = offsets.mark(ids, i, i + len(name))
    iq_token = offsets.span(iq, iq + len("Question"), name=True)[0]
    out = dict(
        L=len(ids),
        i_question=iq_token,
        i_generation=len(ids),
        **{k: v["tokens"] for k, v in marks.items()},
    )
    out["endpoint_signature"] = hashlib.sha256(
        _dump([[k, v["ids"], v["pieces"]] for k, v in marks.items()])
    ).hexdigest()
    out["distance"] = abs(out["b_t"][0] - out["b_s"][0])
    if match_only:
        return ids, out
    setting = row["setting"]
    width = 1024 if setting.startswith("gemma") else 4096 if setting.startswith("exaone") else None
    out.update(ids_sha256=digest_ids(ids), window_width=width, rho=None, within_local_cone=None)
    for name, key in ((src, "src"), (dst, "dst")):
        mark = marks["b_s" if key == "src" else "b_t"]
        out["k_" + key] = (
            dictionary.lookup(row["levels"], names.index(name), name, ids, mark)
            if dictionary is not None
            else None
        )
        out["vis_" + key] = (
            visibility(mark["tokens"], len(ids), width, visible=visible) if width else None
        )

    nodes = {}
    for m in matches:
        line = body.rfind("\n", 0, m.start()) + 1
        # A trimmed-space tokenizer's first overlapping token need not start at column 1.
        token = offsets.span(base + line, base + m.end())[0]
        nodes[m[0]] = dict(
            open=offsets.mark(ids, base + m.start(), base + m.end()),
            line_char=base + line,
            line_token=token,
        )
    if fmt in {"N", "NH"}:
        closes = list(_CLOSE.finditer(body))
        if sorted(m[1] for m in closes) != sorted(names):
            raise ValueError("Missing or duplicate named closing slot")
        for m in closes:
            nodes[m[1]]["close"] = offsets.mark(ids, base + m.start(1), base + m.end(1))
        out["close_to_source"] = out["b_s"][0] - nodes[dst]["close"]["tokens"][0]
    raw = _dump(
        dict(
            nodes=nodes,
            q_s=marks["q_s"],
            q_t=marks["q_t"],
            body=[base, base + len(body)],
            question=iq,
        )
    )
    out["marks"] = base64.b85encode(zlib.compress(raw, 1)).decode("ascii")
    if row["panel"] == "paired":
        out["_ids"] = ids
    return ids, out
