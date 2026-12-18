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
                return {j["fmt"]: 0.4}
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
        self.assertAlmostEqual(report["blocks"]["0"]["single"]["32000"]["auc"]["N"], 0.4)
