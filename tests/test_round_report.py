"""Round-one return bundles, using synthetic text files only."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from zipfile import ZipFile

from ci_rasp.matrix import specs
from ci_rasp.round_report import package
from ci_rasp.storage import sha, write
from ci_rasp.study import complete


class RoundReportTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write(self.root / "identity.json", dict(stage="development", approval="private"))
        write(self.root / "preflight.json", dict(offline={"passed": True}, wall_seconds=3600))

    def result(self, eligible=True):
        run = self.root / "runs" / next(specs("V"))["id"]
        write(run / "done.json", {"stats": {"job": run.name}})
        write(run / "gates/001000.json", dict(step=1000, formats={"N": {"bind": 0.97}}))
        write(
            run / "frames/002000.json",
            dict(step=2000, fresh={"N": {"J": 0.62, "pred": "private"}}),
        )
        event = dict(
            event="train", stage=2, step=2000, peak_mib=777, seconds=22, message="private"
        )
        (run / "train.jsonl").write_text(
            "".join(json.dumps(dict(event, ci=loss)) + "\n" for loss in (0.3, 0.2)) + "{"
        )
        (run / "resume.pt").write_text("private")
        write(self.root / "W-selection.json", dict(selected_wd=0.1))
        write(
            self.root / "V-review.json",
            dict(
                review_eligible=eligible,
                jobs=[dict(gate=True, retained=eligible, within_two_pp=False)],
            ),
        )
        write(self.root / "controls.json", {run.name: {"N": {"J8": {"n": 10, "rate": 0.4}}}})
        write(self.root / "V-jobs.json", {"data": "private"})
        (self.root / "warm.csv").write_text("id,wd\n" + run.name + ",0.1\n")
        paths = [
            self.root / name
            for name in (
                "warm.csv",
                "controls.json",
                "W-selection.json",
                "V-review.json",
                "V-jobs.json",
            )
        ]
        complete(self.root, paths, review_eligible=eligible, wd=0.1)

    def test_review(self):
        self.result()
        path = package(self.root, status="REVIEW", phase="V")
        self.assertEqual(
            path.with_suffix(".zip.sha256").read_text(), f"{sha(path)}  {path.name}\n"
        )
        with ZipFile(path) as z:
            digests = {k: sha256(z.read(k)).hexdigest() for k in z.namelist() if k != "SHA256SUMS"}
            expected = {
                name: digest
                for digest, name in (s.split() for s in z.read("SHA256SUMS").decode().splitlines())
            }
            self.assertEqual(digests, expected)
            self.assertNotIn(b"private", b"".join(z.read(k) for k in z.namelist()))
            self.assertEqual(
                z.read("receipt.txt").decode().strip(), sha(self.root / "complete.json")
            )
            for k in ("warm.csv", "controls.json", "W-selection.json", "V-review.json"):
                self.assertEqual(z.read(k), (self.root / k).read_bytes())

            def rows(k):
                return list(csv.DictReader(z.read(k).decode().splitlines()))

            self.assertEqual(rows("jobs.csv")[0]["peak_mib"], "777")
            self.assertEqual(rows("jobs.csv")[0]["seconds"], "22")
            self.assertEqual(rows("curves.csv")[0]["J"], "0.62")
            self.assertEqual(rows("gates.csv")[0]["bind"], "0.97")
            self.assertEqual([r["ci"] for r in rows("train.csv")], ["0.2"])
            self.assertIn(b"Binding retained | 1/1", z.read("summary.md"))
        original = sha(path)
        self.assertNotEqual(package(self.root, status="REVIEW", phase="V"), path)
        self.assertEqual(sha(path), original)

    def test_receipt_and_eligibility(self):
        self.result(False)
        package(self.root, status="REVIEW_INELIGIBLE", phase="V")
        with self.assertRaises(ValueError):
            package(self.root, status="REVIEW", phase="V")
        write(self.root / "V-jobs.json", {"stale": True})
        with self.assertRaisesRegex(ValueError, "Checksum"):
            package(self.root, status="REVIEW_INELIGIBLE", phase="V")

    def test_stopped(self):
        run = self.root / "runs" / next(specs("W"))["id"]
        write(run / "resume.json", dict(stage=1, step=2000, path="private"))
        write(self.root / "W-selection.json", dict(selected_wd=None))
        (self.root / "warm.csv").write_text("id,wd\n" + run.name + ",0.1\n")
        with ZipFile(
            package(self.root, status="STOPPED", phase="W", reason="Warm-up failed")
        ) as z:
            self.assertNotIn("receipt.txt", z.namelist())
            self.assertIn("warm.csv", z.namelist())
            self.assertIn(b"Neither W setting qualified", z.read("summary.md"))
            self.assertIn(b"2000", z.read("jobs.csv"))
            self.assertNotIn(b"private", z.read("jobs.csv"))

    def test_sidecar_error_keeps_prior_bundle(self):
        original = package(self.root, status="STOPPED", phase="offline")
        with mock.patch("ci_rasp.round_report.atomic", side_effect=OSError):
            with self.assertRaises(OSError):
                package(self.root, status="STOPPED", phase="offline")
        self.assertEqual(list(self.root.glob("*.zip")), [original])
        self.assertTrue(original.with_suffix(".zip.sha256").is_file())

    def test_early_stop(self):
        (self.root / "preflight.json").unlink()
        (self.root / "identity.json").unlink()
        with ZipFile(package(self.root, status="STOPPED", phase="offline")) as z:
            self.assertEqual(json.loads(z.read("status.json"))["phase"], "offline")
            self.assertNotIn("W-selection.json", z.namelist())
