"""Tiny synthetic fixtures only. No confirmation seeds, panels or experiment files."""

import unittest
from collections import Counter
from dataclasses import replace

from ci_rasp.data import alternate, generate, rename, shape_key, train_allowed, validate
from ci_rasp.data.trees import NAMES


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate("train", 80, 3)
        cls.alt = alternate(cls.train, 7)

    def test_reproduction_and_exclusion(self):
        used = set()
        first = generate("train", 40, 18, used)
        self.assertEqual(first, generate("train", 40, 18))
        self.assertEqual(Counter(v.kind for v in first), {"cross": 20, "boundary": 20})
        second = generate("dev", 40, 18, used)
        for views in (first, second):
            validate(views, views[0].group.split(":")[0])
        a, b = ({shape_key(v.levels) for v in bank} for bank in (first, second))
        self.assertTrue(a.isdisjoint(b))
        self.assertEqual(used, a | b)
        self.assertEqual(len(a), 30)  # mirrored twins repeat two shapes per quartet

    def test_ancestor_oracle_and_order(self):
        for bank in (self.train, self.alt):
            for v in bank:
                order = []
                for s, t, y in zip(v.s, v.t, v.y):
                    end = next((i for i in range(t + 1, 40) if v.levels[i] <= v.levels[t]), 40)
                    self.assertEqual(y, int(t < s < end))
                    order.append(0 if s < t else 1 if s < end else 2)
                self.assertEqual(Counter(order), {0: 2, 1: 4, 2: 2})

    def test_all_representations_share_the_same_kb(self):
        from ci_rasp.formats import FORMATS, parse, render

        for v, w in zip(self.train, self.alt):
            for fmt in FORMATS:
                body = render(v, fmt)
                self.assertEqual(parse(body, fmt), (v.levels, v.names))
                self.assertEqual(body, render(w, fmt))

    def test_alternate_keeps_kbs(self):
        self.assertEqual(self.alt, alternate(self.train, 7))
        self.assertTrue({"direction", "hard"} <= {v.kind for v in self.alt})
        for original, alt in zip(self.train, self.alt, strict=True):
            self.assertEqual(
                (original.names, original.levels, original.group),
                (alt.names, alt.levels, alt.group),
            )
            if alt.kind == "direction":
                questions = set(zip(alt.s, alt.t))
                self.assertTrue(any(a == 0 and (b, a) in questions for a, b in questions))

    def test_partition_and_renaming(self):
        for s in NAMES:
            self.assertEqual(sum(train_allowed(s, t) for t in NAMES if t != s), 64)
            self.assertTrue(
                all(train_allowed(s, t) == train_allowed(t, s) for t in NAMES if t != s)
            )
        changed = rename(self.train, 1)
        validate(changed, "train")
        for v, w in zip(self.train, changed):
            self.assertTrue(all(a != b for a, b in zip(v.names, w.names)))
            self.assertEqual(replace(v, names=w.names), w)

    def test_panels(self):
        used = set()
        for split in ("dev4", "fresh"):
            panel = generate(split, 5, 15, used)
            self.assertEqual({max(v.levels) for v in panel}, set(range(4, 9)))
            for v in panel:
                self.assertEqual(v.y, (0, 1, 0, 1))
                self.assertEqual(len(set(v.s)), 1)
                self.assertTrue(all(v.levels[t + 1] > v.levels[t] for t in v.t))
        self.assertEqual(len(used), 10)

    def test_corruption_and_wrong_split_rejected(self):
        v = self.train[0]
        for broken in (
            replace(v, y=tuple(1 - y for y in v.y)),
            replace(v, names=(v.names[1],) + v.names[1:]),
            replace(v, levels=(1, 3) + v.levels[2:]),
            replace(v, group="other"),
        ):
            with self.assertRaises(ValueError):
                validate([broken, *self.train[1:]], "train")
        with self.assertRaises(ValueError):
            validate(self.train, "dev")
        with self.assertRaises(ValueError):
            alternate(generate("dev", 20, 1), 12)
        with self.assertRaises(ValueError):
            generate("train", 21, 1)
        with self.assertRaises(ValueError):
            validate(self.train + self.train, "train")
