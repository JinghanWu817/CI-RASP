"""No active switches, study panels, optimizer updates or GPU required."""

import json
from types import SimpleNamespace
from zipfile import ZipFile
from unittest.mock import patch

import numpy as np
import pytest

from ci_rasp import policy, matrix, study, analysis, scoring, evaluation
from ci_rasp.cli import main
from ci_rasp.rq1 import demo
from ci_rasp.storage import fingerprint, write, read, identity, verify, sha


def test_example_and_symbolic_design():
    d = demo()
    assert d["example_queries_checked"] == 240
    assert d["directions"] == dict(RoPE=20, NoPE=23, v2=21)
    assert [v["tasks"] for v in matrix.describe().values()] == [128, 32, 160, 160, 40]
    assert len(scoring.frames()) == 68
    assert scoring.frames()[-1] == policy.study()["single_steps"] == 128000
    assert scoring.frames()[:36] == scoring.frames(64000)


def test_128k_queues_and_scoring_schedule():
    jobs = list(matrix.jobs("V", 0.1))
    queues = study._queues(jobs, range(4))
    assert sorted(j["id"] for q in queues for j in q) == sorted(j["id"] for j in jobs)
    for q in queues:
        assert sorted(j["depth"] for j in q if j["fmt"] == "mix") == [2, 3, 4, 6]
        assert sum(j["fmt"] != "mix" for j in q) == 4
    assert all(j["warm_steps"] == 24000 and j["joint_steps"] == 128000 for j in jobs)
    totals = {k: v["joint_updates"] for k, v in matrix.describe().items()}
    assert totals == dict(W=0, V=4096000, A=20480000, B=20480000, O=5120000)
    grid = list(matrix.jobs("B", 0.1))
    evaluation._check_schedule("B", grid)
    grid[0]["joint_steps"] = 64000
    with pytest.raises(ValueError, match="budgets"):
        evaluation._check_schedule("B", grid)


def test_block_seeds_are_paired_across_conditions():
    seeds = policy.study()["seeds"]
    assert seeds["W"] == list(range(100, 104))
    assert seeds["V"] == [200, 201]
    assert seeds["formal"] == list(range(20))
    for phase in ("W", "V", "A", "B", "O"):
        expected = seeds[phase if phase in ("W", "V") else "formal"]
        tasks = list(matrix.jobs(phase, wd=None if phase == "W" else 0.1))
        for block, seed in enumerate(expected):
            assert {j["seed"] for j in tasks if j["block"] == block} == {seed}


def test_seed_validation(tmp_path, monkeypatch):
    cfg = policy.study()
    path = tmp_path / "study.json"
    monkeypatch.setattr(policy, "CONFIG", path)
    for change in (
        {"test_seed": cfg["seeds"]["data_seed"]},
        {"V": [200]},
        {"W": [0, 1, 2, 3]},
        {"bootstrap_seed": True},
        {"rq3_seed": "4000"},
    ):
        write(path, dict(cfg, seeds={**cfg["seeds"], **change}))
        with pytest.raises(ValueError):
            policy.study()


def test_directions_undecided_and_sign():
    y = dict(zip(scoring.FORMATS, [1.0, 0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.3]))
    r = scoring.rules()
    assert scoring.score(r, y, "NoPE")[0]["hits"] == 23
    assert scoring.score(r, y, "RoPE")[0]["hits"] == 20
    assert scoring.score(r, y, "v2")[0]["hits"] == 18
    assert scoring.score(r, dict.fromkeys(y, 0.0), "common")[0]["ties"] == 20
    assert scoring.paired_sign_p([1] * 15 + [0] * 5) == pytest.approx(0.020694732666)
    assert scoring.paired_sign_p([1] * 14 + [-1] * 6) > 0.025
    r[0]["NoPE"] = "N"
    with pytest.raises(ValueError):
        scoring.validate_rules(r)


def test_gate_and_warm():
    records = {k: {"N": 0.9} for k in range(1000, 24001, 1000)}
    records[24000]["N"] = 0.99
    assert scoring.gate(records, "N") == (24000, "BELOW_GATE_24K")
    records[23000]["N"] = 0.95
    assert scoring.gate(records, "N") == (24000, "PASS")
    data = {
        wd: {(c, b): (2000, "PASS", 0.99) for c in matrix.cells("W") for b in range(4)}
        for wd in [0.1, 0.3]
    }
    assert scoring.choose_warm(data) == 0.1
    for wd in data:
        for k in list(data[wd])[:2]:
            data[wd][k] = (24000, "BELOW_GATE_24K", 0.94)
        assert scoring.choose_warm(data) == (0.3 if wd == 0.1 else None)


def test_right_censor_and_stability():
    curve = {i: 0.0 for i in scoring.frames()}
    curve[128000] = 1
    last_only = scoring.learning(curve)
    assert last_only["censored"] and last_only["restricted_examples"] == 8192000
    curve[126000] = 0.5
    hit = scoring.learning(curve)
    assert not hit["censored"] and hit["restricted_examples"] == 8192000
    assert hit["auc"] == pytest.approx(2000 / 128000)
    assert scoring.stability(curve, 128000, 2000)["drift"] > 0
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.learning({t: 0.0 for t in scoring.frames(64000)})


def test_switches_and_approval(tmp_path, monkeypatch):
    locked = policy.study().copy()
    for k in policy.FLAGS.values():
        locked.update(dict.fromkeys(k, False))
    monkeypatch.setattr(policy, "study", lambda: locked)
    with pytest.raises(SystemExit):
        main(["run", "--stage", "development", "--workdir", str(tmp_path), "--approval", "absent"])
    for phase in policy.FLAGS:
        with pytest.raises(PermissionError):
            policy.require_approval(tmp_path / "absent", phase)
    assert not list(tmp_path.iterdir())
    locked.update(allow_training=True, allow_data_generation=True, frozen=False)
    x = tmp_path / "review.json"
    a = dict(
        approved=True,
        stage="development",
        release=policy.release_id(),
        run_id="fixture",
    )
    write(x, a)
    assert policy.require_approval(x, "development") == a
    with pytest.raises(PermissionError):
        policy.require_approval(x, "confirmation")
    locked.update(frozen=True, allow_test_access=True, allow_inference=True)
    for phase in ("confirmation", "score", "rq3"):
        record = dict(a, stage=phase, upstream="c" * 64)
        if phase == "confirmation":
            record.update(wd=0.1, ablation=False)
        write(x, record)
        assert policy.require_approval(x, phase) == record
        write(x, dict(record, upstream="invalid"))
        with pytest.raises(ValueError):
            policy.require_approval(x, phase)
    write(x, dict(a, run_id="../escape"))
    with pytest.raises(ValueError):
        policy.require_approval(x, "development")


def test_receipts_and_bundle(tmp_path):
    d = tmp_path / "dev"
    write(d / "identity.json", {"stage": "development"})
    paths = [
        d / name
        for name in [
            "W-selection.json",
            "V-review.json",
            "warm.csv",
            "controls.json",
            "W-jobs.json",
        ]
    ]
    for p in paths:
        write(p, {})
    identity(d / "identity.json", {"stage": "development"})
    study.complete(d, paths)
    rec = study.upstream(d, "development")
    assert rec["identity"] == fingerprint(read(d / "identity.json"))
    z = tmp_path / "return.zip"
    main(["bundle", str(d), "--output", str(z)])
    with ZipFile(z) as f:
        assert set(f.namelist()) == {
            "warm.csv",
            "controls.json",
            "W-selection.json",
            "V-review.json",
            "SHA256SUMS",
            "receipt.txt",
        }
    write(paths[0], {"wrong": True})
    with pytest.raises(ValueError):
        study.upstream(d, "development")
    with pytest.raises(ValueError):
        verify(d, {"../return.zip": sha(z)})


def test_crossed_inference():
    x = np.array([1, 0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.3])
    base = np.tile(x, (20, 5, 1))
    arrays = {k: base for k in ("R01", "R02", "R03")}
    rep = analysis.primary(arrays, range(4, 9), 1, 100)
    assert rep["A"]["overall"] and not rep["A"]["all_directions"]
    assert rep["R01"]["directions"]["Q23"]["degenerate"]
    assert rep["R01"]["directions"]["Q23"]["estimate"] == pytest.approx(0.4)
    assert rep["R01"]["baseline_gains"]["gain_vs_indent"]["estimate"] == pytest.approx(
        rep["R01"]["point"]["gain_vs_indent"]
    )
    boot = analysis.paired_draws([base, base], [4, 5, 6, 7, 8], 2, 50)
    np.testing.assert_allclose(*boot)
    json.dumps(rep, allow_nan=False)


def test_score_integration_tiny_fixture(tmp_path):
    # An algebraic output fixture only. No model, generated study panel or checkpoint.
    views = [SimpleNamespace(y=(0, 1, 0, 1), levels=(h,)) for h in (4, 5, 6, 7, 8)]
    cfg = policy.study()
    cfg["blocks"].update(A=2, B=2)
    cfg["analysis"]["bootstrap_draws"] = 80
    jobs = [j for k in ("A", "B") for j in matrix.specs(k) if j["block"] < 2]
    row = dict(
        acc=1.0,
        J=1.0,
        bind=1.0,
        tree_j=[1] * 5,
        pred=[v.y for v in views],
        endpoint_hits=[[[1, 1]] * 4] * 5,
    )

    def fake_read(path):
        step = int(path.stem)
        task = next(j for j in jobs if j["id"] == path.parent.name)
        keys = ("main",) if step != task["joint_steps"] else ("main", "rename1", "rename2")
        formats = scoring.FORMATS if task["phase"] == "A" else [task["fmt"]]
        # Every B curve improves only after the old 64k endpoint.
        stats = row
        if task["phase"] == "B" and step <= 64000:
            stats = dict(row, J=0.0, acc=0.0, tree_j=[0] * 5, pred=[(1, 0, 1, 0)] * 5)
        return dict(panels={k: dict.fromkeys(formats, stats) for k in keys})

    with (
        patch.object(evaluation, "read", fake_read),
        patch.object(evaluation, "study", lambda: cfg),
    ):
        reports = evaluation.summarize(tmp_path, jobs, views)
    assert all(p.is_file() for p in reports)
    primary = read(tmp_path / "summary/primary.json")
    assert not primary["A"]["overall"] and primary["R03"]["point"]["ties"] == 20
    secondary = read(tmp_path / "summary/secondary.json")
    assert secondary["nope"]["depth"]["2"]["r"] is None
    result = secondary["B2"][0]
    assert result["early"] == result["midpoint_64k"]["auc"] == result["midpoint_64k"]["J"] == 0
    assert result["midpoint_64k"]["censored"]
    assert result["auc"] == pytest.approx(63 / 128)
    assert result["restricted_examples"] == 68000 * 64
    assert not result["censored"] and result["final"] == 1.0


def test_matched_metrics_and_incomplete_blocks():
    from ci_rasp.rq2.controls import matched_controls

    views = []
    for i in range(2):
        views.append(
            SimpleNamespace(
                s=(1,) * 4 + (2,) * 4,
                t=(3, 4, 5, 6) * 2,
                y=tuple((i + x) % 2 for x in (1, 0, 1, 0, 0, 1, 0, 1)),
                kind="cross",
                group="c",
            )
        )
    answers = [v.y for v in views]
    assert all(row["rate"] == 1 for row in matched_controls(views, answers).values())
    assert matched_controls(views, [(0,) * 8] * 2)["cross_focus"]["rate"] == 0
    with pytest.raises(ValueError):
        matched_controls(views[:1], answers[:1])


def test_bank_roundtrip_tiny_development(tmp_path):
    from ci_rasp import banks

    cfg = policy.study()
    cfg["data"].update(train=20, dev=20, dev4=5, fresh=5)
    seed = cfg["seeds"]["data_seed"]
    with patch.object(banks, "study", lambda: cfg):
        result = banks.prepare(tmp_path, "development", seed)
        assert banks.load_banks(tmp_path) == result
        assert set(result) == {"train", "dev", "dev4", "fresh", "alternate"}
        assert banks.prepare(tmp_path, "development", seed) == result
        assert banks.prepare(tmp_path / "copy", "development", seed) == result
        with pytest.raises(ValueError):
            banks.prepare(tmp_path, "development", seed + 1)
        (tmp_path / "train.jsonl").write_text("invalid")
        with pytest.raises(ValueError):
            banks.load_banks(tmp_path)
