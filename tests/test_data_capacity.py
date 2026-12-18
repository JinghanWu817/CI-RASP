"""Pure combinatorial checks. No banks or named trees are constructed here."""

import json
from math import comb
from pathlib import Path
from random import Random
import unittest

from ci_rasp.data import _anchor_schedule, _quota
from ci_rasp.data.trees import HEIGHTS, TRAIN_XOR, _ways


def forest_counts(max_height, nodes=40):
    """Unlabelled rooted forests via multisets of bounded-height rooted trees."""
    trees = [0] * (nodes + 1)
    for height in range(1, max_height + 1):
        # Trees of height h are one root plus a forest of height up to h-1.
        counts = [1] + [0] * nodes
        for size in range(1, nodes + 1):
            if trees[size]:
                for n in range(nodes, size - 1, -1):
                    counts[n] += sum(
                        counts[n - k * size] * comb(trees[size] + k - 1, k)
                        for k in range(1, n // size + 1)
                    )
        yield height, counts
        trees = [0] + counts[:nodes]


class CapacityTest(unittest.TestCase):
    def test_quota_arithmetic(self):
        settings = Path(__file__).resolve().parents[1] / "configs" / "study.json"
        sizes = json.loads(settings.read_text(encoding="utf-8"))["data"]
        sizes["llm_pairs"] = 2 * sizes.pop("paired")
        for split, views in sizes.items():
            total = 0
            for h in HEIGHTS:
                pairs, quartets, trees = _quota(split, views, h)
                total += 2 * pairs + 4 * quartets + trees
                if split in {"train", "dev"}:
                    self.assertTrue(pairs and quartets and not trees)
                elif split == "llm_pairs":
                    self.assertEqual(pairs * 2, views // 5)
                    answers = _anchor_schedule(pairs, h, Random(74))
                    self.assertEqual(2 * sum(answers), pairs)
                else:
                    self.assertEqual(trees, views // 5)
            self.assertEqual(total, views)

    def test_unordered_capacity(self):
        # Fix a root, a nonleaf two-node first branch and a second branch
        # of height h-1 containing a two-node off-path branch at level 3.
        # This gives a four-target witness in h+4 nodes. Adding an arbitrary
        # unordered forest at the root preserves it and gives distinct shapes.
        for h, counts in forest_counts(max(HEIGHTS)):
            if h in HEIGHTS:
                lower_bound = counts[40 - (h + 4)]
                self.assertGreater(lower_bound, 10_000_000)
                self.assertGreaterEqual(_ways(h, 1, 39, False), lower_bound)

    def test_pair_partners(self):
        # Translation by either endpoint makes the difference the only
        # free variable. This checks all pairs without materializing any query.
        for allowed in (TRAIN_XOR, set(range(1, 128)) - TRAIN_XOR):
            for delta in range(1, 128):
                common = {a for a in allowed if a ^ delta in allowed}
                self.assertGreaterEqual(len(common), 4)
                self.assertTrue(common.isdisjoint({0, delta}))
