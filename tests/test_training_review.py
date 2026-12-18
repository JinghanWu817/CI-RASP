"""Pure arithmetic checks for development-only diagnostics."""

from unittest import TestCase, mock

from ci_rasp.rq2 import review


class ReviewTest(TestCase):
    def test_paired_windows(self):
        rows = []

        def add(p, d, f):
            rows.append((dict(phase="V", block=0, pe=p, depth=d, fmt=f), {}))

        for p in review.RULE:
            for d in review.DEPTHS:
                add(p, d, "mix")
        for f in review.FORMATS:
            add("rope", 4, f)

        def toy(folder, j, t):
            if j["fmt"] != "mix":
                return {j["fmt"]: 1.0 if j["fmt"] == "N" and t > 64000 else 0.4}
            y = {k: 0.5 for k in review.FORMATS}
            if j["pe"] == "rope" and j["depth"] == 2:
                y["H"] += 0.3 if t > 112000 else -0.3
            return y

        with mock.patch.object(review, "_fresh", side_effect=toy):
            report = review.trajectory(".", rows)
            with self.assertRaises(ValueError):
                review.trajectory(".", rows[1:])
        avg = report["mean_mixed"]
        self.assertAlmostEqual(avg["P5_L2"]["drift"], 0.12)
        self.assertAlmostEqual(avg["RoPE_P9"]["drift"], 0.2)
        self.assertTrue(avg["RoPE_L2_P4_interaction"]["sign_flip"])
        self.assertAlmostEqual(avg["M01_MD-H"]["late"], -0.075)
        single = report["blocks"]["0"]["single"]
        self.assertAlmostEqual(single["32000"]["auc"]["N"], 0.4)
        self.assertAlmostEqual(single["64000"]["auc"]["N"], 0.4)
        self.assertAlmostEqual(single["128000"]["auc"]["N"], 0.4 + 0.6 * 63 / 128)
        self.assertEqual(single["128000"]["J"]["N"], 1.0)
        self.assertGreater(single["gap_change_64k_to_128k"]["drift"], 0)
