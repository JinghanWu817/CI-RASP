"""Small algebraic fixtures only. Never build or open a study bank."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from ci_rasp import analysis, evaluation
from ci_rasp.rq2 import costs
from ci_rasp.scoring import FORMATS, paired_sign_p
from ci_rasp.storage import atomic, fingerprint, read, sha, write

DEPTHS = (2, 3, 4, 6)


def _tasks():
    for block in range(10):
        for depth in DEPTHS:
            single = FORMATS if depth == 4 else ()
            for fmt, pe in [("mix", "nope"), ("mix", "rope"), *((f, "rope") for f in single)]:
                phase = "A" if fmt == "mix" else "B"
                cell = f"{block+1:02d}-L{depth}-{pe}"
                parent = f"P{cell}-mix"
                task = dict(
                    id=f"{phase}{cell}-{fmt}",
                    phase=phase,
                    fmt=fmt,
                    pe=pe,
                    seed=block,
                    block=block,
                    depth=depth,
                    tau=24000,
                    warm_steps=0,
                    wd=0.3,
                    mode="fork",
                    joint_steps=128000,
                    order=True,
                    parent_id=parent,
                    parent_sha256=fingerprint(parent),
                )
                yield dict(task, signature=fingerprint(task))


def test_grid_schedule_and_counts():
    tasks = list(_tasks())
    assert Counter(t["phase"] for t in tasks) == {"A": 80, "B": 80}
    for phase in ("A", "B"):
        grid = [t for t in tasks if t["phase"] == phase]
        evaluation._check_schedule(phase, grid)
        for invalid in (
            grid[:-1],
            grid + [grid[0]],
            [dict(grid[0], seed=1)] + grid[1:],
            [dict(grid[0], depth=6)] + grid[1:],
            [dict(grid[0], parent_id="P01-L6-rope-mix")] + grid[1:],
            [dict(grid[0], joint_steps=64000)] + grid[1:],
        ):
            with pytest.raises(ValueError):
                evaluation._check_schedule(phase, invalid)
    with pytest.raises(ValueError, match="trained"):
        evaluation._grid({"phase": "P"})
    assert evaluation._counts(tasks, range(640)) == dict(
        jobs=160, snapshots=6160, format_panels=12640, trees=640, question_instances=32358400
    )


def test_score_must_match_task_step_bank_and_weights(tmp_path):
    job = next(_tasks())
    source = evaluation._source(job, 0, "w", "bank")
    path = tmp_path / "000000.json"
    payload = dict(source=source, panels={})
    write(path, payload)
    atomic(path.with_suffix(".digest"), sha(path))
    assert evaluation._read_score(path, source) == {}
    for key in source:
        with pytest.raises(ValueError, match="source"):
            evaluation._read_score(path, dict(source, **{key: "wrong"}))
    write(path, dict(payload, panels={"extra": {}}))
    with pytest.raises(ValueError, match="corrupt"):
        evaluation._read_score(path, source)


def test_ten_paired_seeds_and_degenerate_direction():
    base = np.tile([1.0, 0.9, 0.8, 0.7, 0.1, 0.5, 0.4, 0.3], (10, 5, 1))
    result = analysis.primary(dict.fromkeys(["R01", "R02", "R03"], base), range(4, 9), 1, 30)
    assert result["A"]["intersection_p"] == result["B"]["intersection_p"] == 1 / 1024
    assert not result["A"]["all_directions"]
    assert result["R01"]["directions"]["Q23"]["simultaneous_lower"] is None
    assert result["R02"]["wins_gap"] == result["R02"]["wins_hits"] == 10
    assert paired_sign_p([0] + [1] * 9) == 11 / 1024
    assert paired_sign_p([0, 0] + [1] * 8) == 56 / 1024
    for misses, passes in ((1, True), (2, False)):
        base[:misses] = 0
        result = analysis.primary(dict.fromkeys(["R01", "R02", "R03"], base), range(4, 9), 1, 30)
        assert result["A"]["overall"] is passes
        assert result["B"]["overall"] is passes


def _row(views, yes):
    return dict(
        J=float(yes),
        acc=float(yes),
        bind=1.0,
        src=1.0,
        dst=1.0,
        views=len(views),
        tree_j=[int(yes)] * len(views),
        pred=[v.y if yes else (1, 0, 1, 0) for v in views],
        endpoint_hits=[[[1, 1]] * 4] * len(views),
        final_rms=1.0,
        common_rms=0.1,
    )


def test_checks_per_tree_and_binding():
    views = [SimpleNamespace(y=(0, 1, 0, 1))]
    row = _row(views, True)
    labels = np.array([v.y for v in views])
    evaluation._one(row, labels)
    for change in (
        dict(J=float("nan")),
        dict(tree_j=[0]),
        dict(acc=0.5),
        dict(bind=0.5),
        dict(endpoint_hits=[[[1, 1]] * 3]),
        dict(pred=[[0, 1, 1, 1]]),
    ):
        with pytest.raises(ValueError):
            evaluation._one(dict(row, **change), labels)


def _training(job):
    is_a = job["phase"] == "A"
    parent = job["parent_id"]

    def gate(fmt):
        fail = parent == "P01-L4-rope-mix" and fmt == "N"
        return dict(
            gate_step=24000,
            gate_rates={fmt: 0.85 if fail else 1.0},
            gate_status="BELOW_GATE_FIXED" if fail else "PASS_FIXED",
            first_pass=None if fail else 4000,
            drop=0.0,
            drop_exceeded=False,
            below_95=fail,
            train_gap=0.01,
        )

    details = {fmt: gate(fmt) for fmt in FORMATS}
    rates = {fmt: row["gate_rates"][fmt] for fmt, row in details.items()}
    prefix = dict(
        gate_step=24000,
        gate_rates=rates,
        gate_min=min(rates.values()),
        gate_status="PARENT_FIXED",
        by_format=details,
    )
    digest = job["parent_sha256"]
    parent_done = dict(
        stats=dict(
            **prefix,
            job=parent,
            stage1_sha256=digest,
            joint_steps=0,
            padding_totals={"1": 12, "2": 0},
            token_totals={"1": 128, "2": 0},
            wall_seconds=10.0,
        )
    )
    result = dict(
        signature=job["signature"],
        stats=dict(
            **(prefix if is_a else details[job["fmt"]]),
            job=job["id"],
            parent_id=parent,
            stage1_sha256=digest,
            parent_sha256=digest,
            joint_steps=128000,
            padding_totals={"1": 12, "2": 23},
            token_totals={"1": 128, "2": 256},
            wall_seconds=100.0,
            final_bind=dict.fromkeys(FORMATS if is_a else [job["fmt"]], 1.0),
            retention=dict.fromkeys(
                costs.RETENTION_STEPS, dict.fromkeys(FORMATS, 1.0) if is_a else 1.0
            ),
        ),
        snapshots={f"snapshots/{t:06d}.pt": "x" for t in evaluation._grid(job)},
    )
    return parent_done, result


def test_shared_depth_summary_is_paired_and_no_parent_double_charge(tmp_path, monkeypatch):
    tasks = list(_tasks())
    views = [SimpleNamespace(y=(0, 1, 0, 1), levels=(h,)) for h in range(4, 9)]
    done = {}
    for job in tasks:
        done[job["parent_id"]], done[job["id"]] = _training(job)
    index = {j["id"]: j for j in tasks}

    def fake_read(path):
        return done[path.parent.name]

    def fake_score(path, source):
        j = index[path.parent.name]
        t = int(path.stem)
        # Only the N and NH branches improve after step 64k, yielding 12 of 20 hits.
        if j["phase"] == "A":
            good = j["depth"] == 6 and t == 128000
        else:
            good = j["fmt"] in ("N", "NH") and t > 64000
        panels = ("main", "rename1", "rename2") if t == 128000 else ("main",)
        formats = FORMATS if j["phase"] == "A" else [j["fmt"]]
        return {panel: dict.fromkeys(formats, _row(views, good)) for panel in panels}

    cfg = evaluation.study()
    cfg["analysis"]["bootstrap_draws"] = 30
    monkeypatch.setattr(evaluation, "study", lambda: cfg)
    monkeypatch.setattr(evaluation, "read", fake_read)
    monkeypatch.setattr(evaluation, "_read_score", fake_score)
    paths = evaluation.summarize(tmp_path, tasks[::-1], views, training=tmp_path, bank_hash="b")
    assert len(paths) == 4 and all(p.is_file() for p in paths)
    main = read(tmp_path / "summary/primary.json")
    sec = read(tmp_path / "summary/secondary.json")
    assert not main["A"]["overall"]
    assert main["R01"]["formats"] == main["R02"]["formats"] == dict.fromkeys(FORMATS, 0.25)
    assert main["B"]["intersection_p"] == 1 / 1024
    assert main["R03-shared"]["formats"]["N"] == pytest.approx(63 / 128)
    assert main["R03-shared"]["point"]["hits"] == 12
    assert main["R03-shared"]["depth"] == 4
    assert len(main["R03-shared"]["by_block"]) == 10
    assert set(sec["B_depth"]) == {"4"}
    assert sec["B_depth"]["4"]["formats"] == main["R03-shared"]["formats"]
    assert sec["B_depth"]["4"]["point"]["hits"] == 12
    assert len(sec["B_depth"]["4"]["directions"]) == 20
    assert "B_auc" not in sec["depth_contrasts"]
    assert "Equal mean" not in (tmp_path / "summary/README.md").read_text()
    assert len(sec["B2"]) == 80
    assert sec["B2"][0]["midpoint_64k"]["J"] == 0
    assert sec["B2"][0]["midpoint_64k"]["censored"]
    assert sec["B2"][0]["early"] == 0
    audit = sec["fixed_warmup"]
    assert audit["by_depth"]["4"]["common_pass_B"]["blocks"] == list(range(1, 10))
    assert audit["common_pass_A"]["rope"]["blocks"] == list(range(1, 10))
    assert audit["common_pass_A"]["nope"]["blocks"] == list(range(1, 10))
    assert audit["by_depth"]["4"]["B"]["N"]["status_counts"]["BELOW_GATE_FIXED"] == 1
    assert audit["costs"]["physical"]["examples"] == (80 * 24000 + 160 * 128000) * 64
    assert audit["costs"]["logical"]["examples"] == 160 * 152000 * 64
    assert audit["costs"]["physical"]["seconds"] == 80 * 10 + 160 * 100
    assert audit["costs"]["physical"]["tokens"] == 80 * 128 + 160 * 256
    assert audit["costs"]["physical"]["padding"] == 80 * 12 + 160 * 23
    assert len(audit["parents"]) == 80
    assert audit["parents"]["P01-L4-rope-mix"]["branches"] == 9
    assert audit["parents"]["P01-L4-nope-mix"]["branches"] == 1
    assert Counter(p["branches"] for p in audit["parents"].values()) == {1: 70, 9: 10}
    assert main["counts"]["format_panels"] == 12640
    assert len((tmp_path / "summary/curves.csv").read_text().splitlines()) == 12641
    for grid in (tasks[:-1], tasks + [tasks[0]]):
        with pytest.raises(ValueError):
            evaluation.summarize(tmp_path, grid, views, training=tmp_path, bank_hash="b")


def test_misassigned_parent_is_rejected():
    task = next(_tasks())
    parent, done = _training(task)
    done["stats"]["parent_sha256"] = "wrong"
    with pytest.raises(ValueError, match="parent"):
        costs.training_record(task, done, parent)


def test_unsealed_training_never_reaches_the_test_bank(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected bank access")

    monkeypatch.setattr(evaluation, "prepare", forbidden)
    args = SimpleNamespace(source=tmp_path)
    with pytest.raises(PermissionError):
        evaluation.run(args)
    write(tmp_path / "complete.json", {})
    digest = sha(tmp_path / "complete.json")
    with pytest.raises(PermissionError):
        evaluation.run(args, verified_digest="stale")
    invalid = {"stages": ["A", "B"], "tau": 24000, "wd": 0.3}
    monkeypatch.setattr(
        evaluation, "_setup", lambda *_: (dict(upstream=digest), tmp_path, tmp_path, invalid)
    )
    with pytest.raises(ValueError, match="receipt"):
        evaluation.run(args, verified_digest=digest)


def test_joint_draws_across_depth_changes_and_encodings():
    values = np.zeros((10, 4, 5, 8))
    values[:, 2, :, 0] = 1.0
    values[:, 0, :, 2] = np.arange(10)[:, None] / 10
    values[:, 3, :, 2] = values[:, 0, :, 2] + 0.1
    a = dict(rope=values, nope=values.copy())
    with pytest.raises(ValueError, match="4-layer"):
        analysis.depth_summary(a, values, range(4, 9), 2, 50)
    _, diag = analysis.depth_summary(a, values[:, 2], range(4, 9), 2, 50)
    assert diag["rope"]["N_H_reversal"]
    assert diag["rope"]["N_H_6_minus_4"]["estimate"] == pytest.approx(-1.55)
    assert diag["rope"]["H_A_2_minus_3"]["estimate"] == pytest.approx(0.45)
    # The random effects are equal and cancel draw by draw.
    assert set(diag["N_H_6_minus_4_rope_minus_nope"].values()) == {0}
    values[:, 3, :, 0] = 1.0
    _, diag = analysis.depth_summary(a, values[:, 2], range(4, 9), 2, 50)
    assert not diag["rope"]["N_H_reversal"]


def test_bad_rms_is_rejected():
    views = [SimpleNamespace(y=(0, 1, 0, 1))]
    with pytest.raises(ValueError, match="RMS"):
        evaluation._one(
            dict(_row(views, True), final_rms=float("inf")), np.array([v.y for v in views])
        )


def test_score_folder_requires_one_committed_pair_per_snapshot(tmp_path):
    job = next(_tasks())
    out = tmp_path / "scores" / job["id"]
    out.mkdir(parents=True)
    for t in evaluation._grid(job):
        (out / f"{t:06d}.json").touch()
        (out / f"{t:06d}.digest").touch()
    assert len(evaluation._score_files(tmp_path, [job])) == 18
    (out / "004000.json").touch()
    with pytest.raises(ValueError, match="grid"):
        evaluation._score_files(tmp_path, [job])
    (out / "004000.json").unlink()
    (out / "000000.digest").unlink()
    with pytest.raises(ValueError, match="grid"):
        evaluation._score_files(tmp_path, [job])


def test_parameter_budget_by_depth():
    assert [evaluation.decoder_parameters(d) for d in DEPTHS] == [
        1623298,
        2413058,
        3202818,
        4782338,
    ]
