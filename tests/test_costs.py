"""Synthetic score records only. No generated study panel, optimizer or decoder."""

from types import SimpleNamespace

import pytest

from ci_rasp import evaluation, policy
from ci_rasp.rq2 import costs
from ci_rasp.scoring import FORMATS, frames, learning
from ci_rasp.storage import read


def test_equal_budget_interpolates_joint_tail_only():
    curve = {t: t / 128000 for t in frames()}
    for tau in (3000, 10000, 17000, 24000):
        y = (128000 - tau) / 128000
        assert costs.fixed_budget(curve, tau) == pytest.approx(
            dict(joint_steps=128000 - tau, J=y, auc=y / 2)
        )
    with pytest.raises(ValueError, match="duration"):
        costs.fixed_budget(curve, 0)
    del curve[10000]
    with pytest.raises(ValueError, match="68"):
        costs.fixed_budget(curve, 17000)


def _stats(job):
    fmt = job["fmt"]
    failed = job["block"] == 0 and fmt == "N"
    unstable = job["block"] == 1 and fmt == "NH"
    return dict(
        signature=job["signature"],
        stats=dict(
            job=job["id"],
            joint_steps=128000,
            gate_step=17000,
            gate_status=(
                "BELOW_GATE_FIXED" if failed else "UNSTABLE_FIXED" if unstable else "PASS_FIXED"
            ),
            below_95=failed,
            drop_exceeded=unstable,
            parent_sha256=job.get("parent_sha256"),
            stage1_sha256=job.get("parent_sha256"),
            first_pass=None if failed else 16000,
            gate_rates={fmt: 0.94 if failed else 0.96},
            final_bind={fmt: 0.98},
            drop=0.03 if unstable else 0.0,
            retention={
                k: 0.94 if k == "112000" and failed else 0.95 for k in costs.RETENTION_STEPS
            },
            padding_totals={"1": 12, "2": 23},
            train_gap=0.012,
            token_totals={"1": 123456, "2": 234567},
            wall_seconds=1000.0,
        ),
    )


def test_b2_total_cost_censorship_and_corruption():
    curve = {t: 0.4 for t in frames()}
    job = dict(
        id="b",
        phase="B",
        block=0,
        fmt="H",
        tau=17000,
        warm_steps=17000,
        joint_steps=128000,
        signature="b",
    )
    record = dict(**learning(curve), threshold35=learning(curve, threshold=0.35))
    costs.annotate(record, curve, job, _stats(job))
    assert record["total_examples"] == record["total_restricted_examples"] == 145000 * 64
    assert record["censored"] and record["restricted_examples"] == 128000 * 64
    assert record["retained_late"] and len(record["retention"]) == 8
    assert record["job_examples"] == record["total_examples"]
    low = record["threshold35"]
    assert not low["censored"] and low["total_restricted_examples"] == 17250 * 64
    done = _stats(job)
    done["stats"]["gate_step"] += 1000
    with pytest.raises(ValueError, match="record"):
        costs.annotate(record, curve, job, done)
    done = _stats(job)
    done["stats"]["drop_exceeded"] = True
    with pytest.raises(ValueError, match="record"):
        costs.annotate(record, curve, job, done)
    done = _stats(job)
    del done["stats"]["retention"]["8000"]
    with pytest.raises(ValueError, match="retention"):
        costs.annotate(record, curve, job, done)


def test_b_c_paired_reports_keep_the_same_primary_results(tmp_path, monkeypatch):
    views = [SimpleNamespace(y=(0, 1, 0, 1), levels=(h,)) for h in range(4, 9)]
    cfg = policy.study()
    cfg["blocks"].update(A=7, B=7)
    cfg["analysis"]["bootstrap_draws"] = 10
    jobs = {}
    for phase in ("A", "B", "C"):
        for j in evaluation.specs(phase, selected=0.1, tau=17000):
            if j["block"] >= 7:
                continue
            if phase == "C":
                j.update(
                    parent_id=f"P{j['block']+1:02d}-L4-rope-mix",
                    parent_sha256=f"{j['block']:064x}",
                )
            j["signature"] = j["id"]
            jobs[j["id"]] = j

    def fake_read(path):
        j = jobs[path.parent.name]
        if path.name == "done.json":
            return _stats(j)
        t = int(path.stem)
        panels = ("main", "rename1", "rename2") if t == 128000 else ("main",)
        formats = FORMATS if j["phase"] == "A" else [j["fmt"]]
        # Only C's N and NH get a full unit of AUC. B always ties.
        yes = j["phase"] == "C" and j["fmt"] in ("N", "NH")
        row = dict(
            acc=float(yes),
            J=float(yes),
            bind=1.0,
            tree_j=[int(yes)] * len(views),
            pred=[v.y if yes else (1, 0, 1, 0) for v in views],
            endpoint_hits=[[[1, 1]] * 4] * len(views),
        )
        return dict(panels={k: dict.fromkeys(formats, row) for k in panels})

    monkeypatch.setattr(evaluation, "read", fake_read)
    monkeypatch.setattr(evaluation, "study", lambda: cfg)
    short = [j for j in jobs.values() if j["phase"] != "C"]
    path = tmp_path / "summary"
    assert len(evaluation.summarize(tmp_path, short, views, training=tmp_path)) == 4
    baseline = read(path / "primary.json")
    assert "C" not in read(path / "secondary.json")["fixed_warmup"]
    full = list(jobs.values())
    evaluation.summarize(tmp_path, full[::-1], views, training=tmp_path)
    assert read(path / "primary.json") == baseline
    report = read(path / "secondary.json")
    assert len(report["B2"]) == 56
    audit = report["fixed_warmup"]
    assert audit["budget_128k"]["auc"]["point"]["ties"] == 20
    assert audit["B"]["N"]["status_counts"]["BELOW_GATE_FIXED"] == 1
    assert audit["B"]["N"]["retained_late"] == 6
    assert audit["B"]["N"]["final_at_95"] == 7
    assert audit["B"]["NH"]["status_counts"]["UNSTABLE_FIXED"] == 1
    assert audit["C"]["audit"]["NH"]["status_counts"]["UNSTABLE_FIXED"] == 1
    assert audit["common_pass_B"]["blocks"] == [2, 3, 4, 5, 6]
    assert audit["C"]["common_pass_C"]["blocks"] == [2, 3, 4, 5]
    assert len(audit["C"]["rows"]) == 48
    assert audit["C"]["rows"][0]["job_examples"] == 128000 * 64
    accounting = audit["C"]["costs"]
    assert len(accounting["parents"]) == 6
    assert accounting["branch_seconds_excluding_parents"] == 48000
    assert accounting["logical"]["examples"] == 48 * 145000 * 64
    assert accounting["physical"]["examples"] == (6 * 17000 + 48 * 128000) * 64
    assert accounting["physical"]["tokens"] == 6 * 123456 + 48 * 234567
    assert accounting["physical"]["padding"] == 6 * 12 + 48 * 23
    assert audit["C"]["rows"][0]["warm_examples_in_format"] == 17000 * 8
    assert len(audit["C"]["paired"]) == 6
    assert audit["C"]["mean_delta_G"] == pytest.approx(12 / 20)
    assert audit["C"]["paired"][0]["C"]["rank"]["H"] == 3
    changed = audit["C"]["paired"][0]["changed_directions"]
    assert len(changed) == 12 and all(v == ["tie", "hit"] for v in changed.values())
    assert "Shared warm-up" in (path / "README.md").read_text()
    with pytest.raises(ValueError, match="Incomplete"):
        costs.report(report["B2"], audit["C"]["rows"][:-1], 7)
    with pytest.raises(ValueError, match="duplicate"):
        costs.report(report["B2"], audit["C"]["rows"] * 2, 7)
    with pytest.raises(ValueError, match="trained"):
        evaluation._grid({"phase": "P"})
    audit["C"]["rows"][0]["warm_tokens"] += 1
    with pytest.raises(ValueError, match="parent costs"):
        costs.report(report["B2"], audit["C"]["rows"], 7)


def test_fork_schedule_has_only_joint_updates():
    grid = list(evaluation.specs("C", tau=17000))
    assert len(grid) == 48
    assert set(j["block"] for j in grid) == set(range(6))
    assert all(j["warm_steps"] == 0 and evaluation._grid(j) == frames() for j in grid)
    evaluation._check_schedule("C", grid, 17000)
    grid[0]["tau"] = 18000
    with pytest.raises(ValueError, match="matrix"):
        evaluation._check_schedule("C", grid, 17000)
