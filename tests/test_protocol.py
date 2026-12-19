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
    assert [v["tasks"] for v in matrix.describe().values()] == [48, 48, 192]
    assert len(scoring.frames()) == 68
    assert scoring.frames()[-1] == policy.study()["single_steps"] == 128000
    assert scoring.frames()[:36] == scoring.frames(64000)


def test_128k_queues_and_scoring_schedule():
    tasks = [j for stage in matrix.STAGES for j in matrix.jobs(stage)]
    assert len(tasks) == len({j["id"] for j in tasks}) == 288
    assert sum(j["warm_steps"] for j in tasks) == 1152000
    assert sum(j["joint_steps"] for j in tasks) == 30720000
    assert sum(len(evaluation._grid(j)) for j in tasks if j["phase"] != "P") == 13488
    assert all(j["tau"] == 24000 and j["wd"] == 0.3 for j in tasks)
    assert all(
        j["mode"] == "fork" and not j["warm_steps"] and j["joint_steps"] == 128000
        for j in tasks
        if j["phase"] != "P"
    )
    assert study.priority(tasks[-8]) > 0


def test_block_seeds_are_paired_across_conditions():
    from collections import Counter

    assert policy.study()["seeds"]["formal"] == list(range(6))
    parents = {matrix.parent_key(p): (p, fingerprint(p)) for p in matrix.jobs("P")}
    assert len(parents) == 48
    a, b = [matrix.assigned(s, "hash", "release", parents) for s in ("A", "B")]
    assert all(j["seed"] == j["block"] and j["pe"] == "rope" for j in b)
    assert len(evaluation._ordered(a + b)) == 240
    n = Counter(j["parent_id"] for j in a + b)
    assert Counter(n.values()) == {9: 24, 1: 24}
    assert {j["depth"] for j in b} == {2, 3, 4, 6}
    b[-1]["joint_steps"] = 64000
    with pytest.raises(ValueError):
        evaluation._ordered(a + b)


def test_seed_validation(tmp_path, monkeypatch):
    cfg = policy.study()
    path = tmp_path / "study.json"
    monkeypatch.setattr(policy, "CONFIG", path)
    for change in (
        {"test_seed": cfg["seeds"]["data_seed"]},
        {"formal": [0] * 6},
        {"formal": [0, 1]},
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


def test_six_block_threshold():
    assert scoring.paired_sign_p([1] * 6) == 1 / 64
    assert scoring.paired_sign_p([1] * 5 + [0]) == 7 / 64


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
    with pytest.raises(PermissionError):
        policy.require_approval(x, "confirmation")
    locked.update(frozen=True, allow_test_access=True, allow_inference=True)
    for stage in policy.FLAGS:
        a = dict(approved=True, stage=stage, release=policy.release_id(), run_id="fixture")
        if stage == "confirmation":
            a.update(wd=0.3, tau=24000)
        else:
            a.update(upstream="c" * 64)
        write(x, a)
        assert policy.require_approval(x, stage) == a
        write(x, dict(a, upstream="invalid", wd=0.1))
        with pytest.raises(ValueError):
            policy.require_approval(x, stage)
        write(x, dict(a, run_id="../escape"))
        with pytest.raises(ValueError):
            policy.require_approval(x, stage)


def test_receipts_and_bundle(tmp_path):
    d = tmp_path / "main"
    write(d / "identity.json", {"stage": "confirmation"})
    paths = [d / "warm.csv", d / "controls.json"]
    for p in paths:
        write(p, {})
    identity(d / "identity.json", {"stage": "confirmation"})
    study.complete(d, paths)
    rec = study.upstream(d, "confirmation")
    assert rec["identity"] == fingerprint(read(d / "identity.json"))
    z = tmp_path / "return.zip"
    main(["bundle", str(d), "--output", str(z)])
    with ZipFile(z) as f:
        assert set(f.namelist()) == {"warm.csv", "controls.json", "SHA256SUMS", "receipt.txt"}
    write(paths[0], {"wrong": True})
    with pytest.raises(ValueError):
        study.upstream(d, "confirmation")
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
