"""CPU-only RQ2 checks, including optimizer steps on a hand-built fixture."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from ci_rasp.formats import FORMATS
    from ci_rasp.rq2 import batches, network, persistence, worker, inference


def fixture():
    return SimpleNamespace(
        names=tuple(f"v{i:02d}" for i in range(40)),
        levels=(1, 2, 3, 2, 3) + (2,) * 35,
        s=(2, 2, 2, 2, 4, 4, 4, 4),
        t=(0, 1, 3, 4, 0, 3, 1, 2),
        y=(1, 1, 0, 0, 1, 1, 0, 0),
    )


@unittest.skipUnless(HAS_TORCH, "Requires the RQ2 PyTorch extra")
class TrainingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_schedule(self):
        c = worker.Settings()
        for warm, cap in ((True, 24000), (False, 128000)):
            self.assertAlmostEqual(
                worker.rate(c, 500, cap, warm), c.warm_peak if warm else c.joint_peak
            )
            self.assertAlmostEqual(worker.rate(c, cap, cap, warm), c.lr_floor)
        self.assertEqual(worker.rate(c, 12000, 24000, True), c.warm_peak)
        from ci_rasp.scoring import frames

        self.assertGreater(worker.rate(c, 64000, 128000, False), c.lr_floor)
        saved = [t for t in range(128001) if worker.is_snapshot(t, 128000, False)]
        self.assertEqual(saved, frames())
        self.assertEqual(sum(worker.is_snapshot(t, 128000, True) for t in range(128001)), 9)

    def test_paired_streams(self):
        for warm in (True, False):
            plan = batches.epoch_plan(17, 1, 64, warm)
            self.assertTrue(np.array_equal(plan, batches.epoch_plan(17, 1, 64, warm)))
            self.assertFalse(np.array_equal(plan, batches.epoch_plan(17, 2, 64, warm)))
            for slot in range(8):
                self.assertTrue(
                    np.array_equal(np.sort(plan[:, slot].ravel()), np.arange(512 if warm else 64))
                )
            if warm:
                self.assertTrue(all(len(np.unique(ids // 8)) == 64 for ids in plan))

    def test_batch_order_after_restart(self):
        seed = 100
        children = [batches.seed_for(seed, role) for role in ("order", "warm", "joint")]
        self.assertEqual(len({seed, *children}), 4)
        v = fixture()
        views = [
            SimpleNamespace(**{**vars(v), "names": tuple(f"v{i+j:02d}" for i in range(40))})
            for j in range(8)
        ]
        mixed = batches.Bank(views, FORMATS, "cpu", views)
        for warm in (True, False):
            # Cross the epoch boundary. The second bank starts directly at step 11.
            for t in range(1, 12):
                expected = next(mixed.batches(t, seed, warm, 64))
            single = batches.Bank(views, ("MD",), "cpu", views)
            actual = next(single.batches(11, seed, warm, 64))
            self.assertEqual(mixed.digest, single.digest)
            for key in ("q", "st", "y"):
                self.assertTrue(torch.equal(getattr(actual, key), getattr(expected, key)))

    def test_logical_batches_and_alternation(self):
        v = fixture()
        alt = SimpleNamespace(
            **{k: tuple(reversed(x)) if k in ("s", "t", "y") else x for k, x in vars(v).items()}
        )
        bank = batches.Bank([v], FORMATS, "cpu", [alt])
        for warm in (True, False):
            for t in (1, 2, 3):
                parts = list(bank.batches(t, 17, warm, 24))
                self.assertEqual([b.y.numel() for b in parts], [24, 24, 16])
                if not warm:
                    self.assertEqual(parts[0].y[0].tolist(), list(v.y if t % 2 else alt.y))

    def test_packed_logits_and_candidate_isolation(self):
        for pe, depth, fmt in [("nope", 2, "MD"), ("rope", 6, "JI")]:
            arm = network.Arm(17, depth, pe)
            b = next(batches.Bank([fixture()], (fmt,), "cpu").panel(0, 1))
            with torch.no_grad():
                pred = arm(b.x, b.q, b.length, b.pos)
                perm = arm(b.x, b.q, b.length, b.pos.flip(1))
                self.assertTrue(torch.equal(pred[0], perm[0]))
                scores = network.candidate_scores(arm.base, b.x, b.q[:, 0], b.length, b.pos)
                torch.testing.assert_close(scores, pred[2][:, :, 0], atol=1e-6, rtol=1e-5)
                x = b.x.repeat(8, 1, 1)
                x[:, -3:] = b.q[0]
                solo = arm.base(x, b.length.repeat(8))
                torch.testing.assert_close(solo, pred[0][0], atol=2e-6, rtol=1e-5)
                self.assertEqual(tuple(pred[1].shape), (1, 8, 256))

    def test_offline_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decoder.pt"
            arm = network.Arm(17, 2, "rope")
            persistence.save(
                path,
                dict(
                    kind="decoder", depth=2, pe="rope", formats=["N"], model=arm.base.state_dict()
                ),
            )
            v = fixture()
            row = inference.evaluate_checkpoint(path, [v], ("N",), "cpu")["N"]
            self.assertEqual(row["J"], float(tuple(row["pred"][0]) == v.y))
            self.assertEqual(row["tree_j"], [int(row["J"])])
            self.assertEqual(len(row["endpoint_hits"][0]), len(v.y))

    def test_l2_gradient(self):
        arm = network.Arm(17, 2, "rope")
        head = network.head_init(9)
        b = next(batches.Bank([fixture()], ("N",), "cpu").panel(0, 1))
        loss, _ = worker.loss_and_stats(arm, head, b, False)
        loss.backward()
        for p in (head[1].weight, arm.base.answer.weight, arm.base.blocks[1].qkv.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0)

    def test_binding_decay_only_updates_participating_rows(self):
        from ci_rasp.rq2.preflight import _binding_guard

        with tempfile.TemporaryDirectory() as tmp:
            for wd in (0.1, 0.3):
                with self.subTest(wd=wd):
                    result = _binding_guard("cpu", tmp, wd)
                    self.assertEqual(result, dict(wd=wd, fused=False, checkpoint_verified=True))

    def test_preflight_detects_decay_regression_after_resume(self):
        from unittest.mock import patch
        from ci_rasp.rq2.preflight import _binding_guard

        protected = worker._binding_step

        @torch.no_grad()
        def corrupt(base, opt, absent):
            protected(base, opt, absent)
            if opt.state[base.blocks[1].qkv.weight]["step"].item() == 2:
                target(base)[row].mul_(0.99)

        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "_binding_step", corrupt):
            for target, row, name in (
                (lambda m: m.blocks[1].qkv.weight, 64, "blocks.1.qkv.weight"),
                (lambda m: m.literal.weight, 19, "literal.weight"),  # XML opener absent in MD
                (lambda m: m.name.weight, 128, "name.weight"),
            ):
                with self.subTest(name=name), self.assertRaisesRegex(FloatingPointError, name):
                    _binding_guard("cpu", tmp, 0.3)

    def test_order_resume_preserves_local_stage1(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage1 = Path(tmp) / "stage1.pt"
            src = Path(tmp) / "source.pt"
            net = SimpleNamespace(base=torch.nn.Linear(1, 1))
            meta = {"seed": 17}
            job = dict(
                warm_start=str(src),
                warm_sha256=persistence.save(
                    src,
                    dict(
                        kind="stage1",
                        model=net.base.state_dict(),
                        gate={"gate_step": 1},
                        identity="base",
                        **meta,
                    ),
                ),
            )
            worker._restore_decoder(net, job, stage1, "paired", meta, None)
            before = persistence.digest(stage1)
            recovered = dict(
                model=net.base.state_dict(), gate={"gate_step": 1}, stage1_sha256=before
            )
            src.unlink()
            worker._restore_decoder(net, job, stage1, "paired", meta, recovered)
            self.assertEqual(before, persistence.digest(stage1))
            stage1.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                worker._restore_decoder(net, job, stage1, "paired", meta, recovered)

    def test_resume_rejects_other_identity_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = persistence.Resume(root, "job")
            state.commit(1, 4, t=torch.ones(2))
            state.commit(2, 7, t=torch.zeros(2))
            self.assertEqual(persistence.Resume(root, "job").restore()["step"], 7)
            with self.assertRaises(ValueError):
                persistence.Resume(root, "other").restore()
            (root / "resume-1.pt").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                persistence.Resume(root, "job").restore()
