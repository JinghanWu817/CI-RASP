"""Shared warm-up provenance checks using a toy decoder and temporary files."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from ci_rasp.formats import FORMATS
    from ci_rasp.rq2.fork import restore_parent, validate_assignment
    from ci_rasp.rq2.persistence import Resume, save, write_json


@unittest.skipUnless(HAS_TORCH, "Requires the RQ2 PyTorch extra")
class SharedParentChecks(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.net = SimpleNamespace(base=torch.nn.Linear(1, 1, bias=False))
        self.path = self.root / "P01-L4-rope-mix" / "stage1.pt"
        self.stage1 = self.root / "B01-L4-rope-N" / "stage1.pt"
        common = dict(seed=0, wd=0.3, tau=24000, depth=4, pe="rope")
        gate = {
            f: dict(
                gate_step=24000,
                gate_status="BELOW_GATE_FIXED" if f == "N" else "PASS_FIXED",
                gate_min=0.7 if f == "N" else 0.99,
                gate_rates={f: 0.7 if f == "N" else 0.99},
            )
            for f in FORMATS
        }
        self.parent = dict(
            kind="stage1",
            job_id=self.path.parent.name,
            phase="P",
            identity="shared-warmup",
            formats=list(FORMATS),
            model={"weight": torch.ones(1, 1)},
            gate=dict(
                gate_step=24000,
                gate_rates={f: row["gate_rates"][f] for f, row in gate.items()},
                gate_min=0.7,
                gate_status="PARENT_FIXED",
                by_format=gate,
            ),
            token_totals={"1": 123, "2": 0},
            padding_totals={"1": 45, "2": 0},
            **common,
        )
        self.job = dict(
            phase="B",
            mode="fork",
            order=True,
            warm_steps=0,
            joint_steps=128000,
            block=0,
            id=self.stage1.parent.name,
            fmt="N",
            parent_id=self.path.parent.name,
            parent_sha256=save(self.path, self.parent),
            **common,
        )
        write_json(
            self.path.parent / "worker.json",
            dict(id=self.job["parent_id"], identity=self.parent["identity"]),
        )

    def test_all_eight_children_have_identical_prefix_and_separate_gates(self):
        for fmt in FORMATS:
            child = self.root / f"B01-L4-rope-{fmt}" / "stage1.pt"
            job = dict(self.job, id=child.parent.name, fmt=fmt)
            with torch.no_grad():
                self.net.base.weight.zero_()
            gate, tokens, padding = restore_parent(self.net, job, child, None)
            self.assertEqual(self.net.base.weight.item(), 1)
            self.assertEqual(gate, self.parent["gate"]["by_format"][fmt])
            self.assertEqual(tokens, self.parent["token_totals"])
            self.assertEqual(padding, self.parent["padding_totals"])
            for suffix in (".pt", ".sha256.json"):
                self.assertEqual(
                    child.with_suffix(suffix).read_bytes(),
                    self.path.with_suffix(suffix).read_bytes(),
                )
                self.assertFalse(child.with_suffix(suffix).samefile(self.path.with_suffix(suffix)))

    def test_mixed_child_receives_all_eight_parent_gate_records(self):
        for depth in (2, 3, 4, 6):
            for pe in ("rope", "nope"):
                with self.subTest(depth=depth, pe=pe):
                    suffix = f"10-L{depth}-{pe}-mix"
                    parent = self.root / ("P" + suffix) / "stage1.pt"
                    child = self.root / ("A" + suffix) / "stage1.pt"
                    source = dict(self.parent, seed=9, depth=depth, pe=pe, job_id="P" + suffix)
                    write_json(
                        parent.parent / "worker.json",
                        dict(id="P" + suffix, identity=source["identity"]),
                    )
                    job = dict(
                        self.job,
                        block=9,
                        seed=9,
                        depth=depth,
                        pe=pe,
                        fmt="mix",
                        phase="A",
                        id="A" + suffix,
                        parent_id="P" + suffix,
                        parent_sha256=save(parent, source),
                    )
                    gate, _, _ = restore_parent(self.net, job, child, None)
                    self.assertEqual(gate, source["gate"])

    def test_single_reader_rejects_other_correctly_paired_parents(self):
        for depth in (2, 3, 4, 6):
            for pe in ("rope", "nope"):
                if (depth, pe) == (4, "rope"):
                    continue
                job = dict(
                    self.job,
                    depth=depth,
                    pe=pe,
                    id=f"B01-L{depth}-{pe}-N",
                    parent_id=f"P01-L{depth}-{pe}-mix",
                )
                with self.subTest(depth=depth, pe=pe), self.assertRaises(ValueError):
                    validate_assignment(job)

    def test_missing_parent_identity_fails_before_branch_copy(self):
        (self.path.parent / "worker.json").unlink()
        with self.assertRaises(ValueError):
            restore_parent(self.net, self.job, self.stage1, None)
        self.assertFalse(self.stage1.exists())

    def test_worker_gate_keeps_a_branch_with_unstable_binding(self):
        from ci_rasp.rq2.worker import _finish_gate

        for step in range(1000, 24001, 1000):
            formats = {
                fmt: dict(
                    hits=7680 if fmt == "N" and step == 24000 else 8000,
                    bind=0.96 if fmt == "N" and step == 24000 else 1.0,
                )
                for fmt in FORMATS
            }
            record = dict(step=step, formats=formats, probe=formats, passed=True)
            write_json(self.path.parent / "gates" / f"{step:06d}.json", record)
        gate = _finish_gate(self.path.parent, record)
        digest = save(self.path, dict(self.parent, gate=gate))
        child, _, _ = restore_parent(
            self.net, dict(self.job, parent_sha256=digest), self.stage1, None
        )
        self.assertEqual(child["gate_status"], "UNSTABLE_FIXED")
        self.assertEqual(child["gate_rates"], {"N": 0.96})

    def test_wrong_source_even_with_recomputed_hash(self):
        changes = (
            dict(seed=1),
            dict(wd=0.1),
            dict(tau=4000),
            dict(depth=3),
            dict(pe="nope"),
            dict(formats=["N"]),
            dict(job_id="P02-L4-rope-mix"),
            dict(phase="A"),
            dict(kind="decoder"),
            dict(identity="another-job"),
            dict(gate=dict(self.parent["gate"], gate_step=4000)),
            dict(gate=dict(gate_step=24000, by_format={})),
            dict(
                gate=dict(
                    gate_step=24000,
                    by_format=dict(
                        self.parent["gate"]["by_format"], N=self.parent["gate"]["by_format"]["MD"]
                    ),
                )
            ),
            dict(token_totals={"1": 123, "2": 17}),
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                checksum = save(self.path, dict(self.parent, **change))
                restore_parent(self.net, dict(self.job, parent_sha256=checksum), self.stage1, None)
        self.assertFalse(self.stage1.exists())

    def test_wrong_per_format_status_or_rate_cannot_reach_a_branch(self):
        gate = self.parent["gate"]
        for change in (dict(gate_status="PARENT_FIXED"), dict(gate_min=0.99)):
            bad = dict(gate["by_format"]["N"], **change)
            altered = dict(gate, by_format=dict(gate["by_format"], N=bad))
            checksum = save(self.path, dict(self.parent, gate=altered))
            with self.subTest(change=change), self.assertRaises(ValueError):
                restore_parent(self.net, dict(self.job, parent_sha256=checksum), self.stage1, None)
            self.assertFalse(self.stage1.exists())

    def test_wrong_assignment_or_hash(self):
        for change in (
            dict(block=1),
            dict(seed=True),
            dict(block=False),
            dict(mode="fixed"),
            dict(order=False),
            dict(warm_steps=1),
            dict(pe="nope", id="B01-L4-nope-N", parent_id="P01-L4-nope-mix"),
            dict(depth=2),
            dict(parent_id="P01-L2-rope-mix"),
            dict(phase="A"),
            dict(fmt="mix"),
            dict(parent_id="../P01-L4-rope-mix"),
            dict(parent_sha256="0" * 64),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                restore_parent(self.net, dict(self.job, **change), self.stage1, None)
        self.assertFalse(self.stage1.exists())

    def test_restart_after_crash_between_copy_and_sidecar(self):
        self.stage1.parent.mkdir()
        self.stage1.write_bytes(self.path.read_bytes())
        restore_parent(self.net, self.job, self.stage1, None)
        self.assertEqual(
            self.stage1.with_suffix(".sha256.json").read_bytes(),
            self.path.with_suffix(".sha256.json").read_bytes(),
        )

    def test_joint_resume_uses_trained_weights_preserves_provenance_and_counts(self):
        gate, tokens, padding = restore_parent(self.net, self.job, self.stage1, None)
        tokens["2"], padding["2"] = 60, 10
        saved = Resume(self.stage1.parent, "branch")
        saved.commit(
            2,
            1,
            gate=gate,
            stage1_sha256=self.job["parent_sha256"],
            model={"weight": torch.full((1, 1), 3.0)},
            token_totals=tokens,
            padding_totals=padding,
        )
        recovered = Resume(self.stage1.parent, "branch").restore()
        self.assertEqual(
            restore_parent(self.net, self.job, self.stage1, recovered), (gate, tokens, padding)
        )
        self.assertEqual(self.net.base.weight.item(), 3)
        for change in (
            dict(stage=1),
            dict(stage1_sha256="a" * 64),
            dict(gate=self.parent["gate"]["by_format"]["MD"]),
            dict(token_totals={"1": 999, "2": 60}),
            dict(padding_totals={"1": 999, "2": 10}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                restore_parent(self.net, self.job, self.stage1, dict(recovered, **change))
        for suffix in (".pt", ".sha256.json"):
            path = self.stage1.with_suffix(suffix)
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                restore_parent(self.net, self.job, self.stage1, recovered)
            self.assertEqual(path.read_bytes(), original + b" ")
            path.write_bytes(original)
        self.stage1.unlink()
        with self.assertRaises(ValueError):
            restore_parent(self.net, self.job, self.stage1, recovered)
        self.assertFalse(self.stage1.exists())
