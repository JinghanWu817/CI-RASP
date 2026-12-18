"""W/V and C return archives from synthetic counters only."""

import csv
import json
from zipfile import ZipFile

import pytest

from ci_rasp.formal_report import SCORES, package_formal
from ci_rasp.formats import FORMATS
from ci_rasp.matrix import specs
from ci_rasp.policy import release_id
from ci_rasp.round_report import package
from ci_rasp.storage import fingerprint, read, sha, write
from ci_rasp.study import complete


def _parent(seed, low):
    return dict(
        minimum={f: low if f == "N" else 0.98 for f in FORMATS},
        worst_seed=dict.fromkeys(FORMATS, seed),
        below_90=["N"] if low < 0.90 else [],
    )


def _receipt(folder, stage, contents, **fields):
    write(folder / "identity.json", dict(run_id=folder.name, release=release_id(), stage=stage))
    for name, data in contents.items():
        write(folder / name, data)
    complete(folder, [folder / name for name in contents], **fields)
    return fingerprint(read(folder / "complete.json"))


def _development(root, stop=None):
    dev = root / "rq2-dev"
    approved = stop is None
    selected = stop != "W"
    tau = 15000 if selected else None
    wd = 0.1 if selected else None
    candidate = dict(
        wd=0.1,
        tau=15000,
        eligible=selected,
        a_pass=32,
        b_pass=32 if selected else 28,
        a_by_cell={"L4-rope": 4},
        b_by_format=dict(dict.fromkeys(FORMATS, 4), N=4 if selected else 0),
        details=[dict(below_95=not selected, drop_exceeded=not selected, high_exempt=selected)],
    )
    w = dict(selected_wd=wd, wd=wd, tau=tau, candidates=[candidate], c_parent=_parent(103, 0.94))
    decision = dict(release=release_id(), approved=approved, wd=wd, tau=tau)
    if not selected:
        write(dev / "W-selection.json", dict(w, raw="private"))
        (dev / "warm.csv").write_text("id,raw\n0,private\n")
        write(root / "decision.json", decision)
        return
    v = dict(
        wd=wd,
        tau=tau,
        approved=approved,
        checks={"b_floor": approved},
        c_parent=_parent(200, 0.88),
        counts=dict(a_pass=16, a_cells=8, b_pass=15, b_cells=8, b_min=0.93 if approved else 0.91),
    )
    review = dict(review_eligible=approved, tau=tau, jobs=[])
    parent = _receipt(
        dev,
        "development",
        {
            "W-selection.json": w,
            "V-warm.json": v,
            "V-review.json": review,
            "warm.csv": {},
            "controls.json": {},
        },
        review_eligible=approved,
        wd=wd,
        tau=tau,
    )
    decision.update(
        development_sha256=sha(dev / "complete.json"),
        c_parent=dict(W=w["c_parent"], V=v["c_parent"], below_90=["N"]),
    )
    write(root / "decision.json", decision)
    return parent


def test_unqualified_w_reports_both_causes_without_raw_records(tmp_path):
    _development(tmp_path, "W")
    with ZipFile(package_formal(tmp_path, status="REVIEW", phase="W")) as z:
        assert b"Below 95% in 1, excessive drop in 1" in z.read("summary.md")
        assert b"private" not in b"".join(z.read(k) for k in z.namelist())
        assert "dev/W-windows.csv" in z.namelist()
        assert "dev/V-warm.json" not in z.namelist()


def test_failed_v_prevents_joint_jobs(tmp_path):
    _development(tmp_path, "V")
    dev = tmp_path / "rq2-dev"
    run = dev / "runs" / next(specs("V"))["id"]
    write(run / "warm-done.json", {"stats": {"seed": 200}})
    write(dev / "runs" / next(specs("VP"))["id"] / "done.json", {"stats": {"seed": 200}})
    rates = {"N": {"bind": 0.95, "binding_ce": 0.22, "pred": "private"}}
    write(run / "gates/001000.json", dict(step=1000, formats=rates, dv=rates, probe=rates))
    with ZipFile(package_formal(tmp_path, status="REVIEW", phase="V")) as z:
        counts = json.loads(z.read("status.json"))["completed"]
        assert counts["V"] == 0 and counts["V warm-up"] == counts["VP"] == 1
        assert b"Joint training was skipped" in z.read("summary.md")
        assert b"b_floor" in z.read("summary.md")
        rows = list(csv.DictReader(z.read("dev/gates.csv").decode().splitlines()))
        assert {r["panel"] for r in rows} == {"D_W", "D_V", "train"}
        assert all(r["binding_ce"] == "0.22" for r in rows)
        assert b"private" not in z.read("dev/gates.csv")
    with ZipFile(package(dev, status="REVIEW_INELIGIBLE", phase="V")) as z:
        assert "V-warm.json" in z.namelist()


def test_pause_before_c_has_parent_minima_and_no_formal_outputs(tmp_path):
    _development(tmp_path)
    with ZipFile(package_formal(tmp_path, status="REVIEW", phase="C-review")) as z:
        assert z.read("decision.json") == (tmp_path / "decision.json").read_bytes()
        assert b"94.00% (103) | 88.00% (200)" in z.read("summary.md")
        assert b"(<90%)" in z.read("summary.md")
        assert json.loads(z.read("status.json"))["include_c"] is None
        assert not any(n.startswith(("main/", "summary/")) for n in z.namelist())
    (tmp_path / "rq2-main").mkdir()
    with pytest.raises(ValueError):
        package_formal(tmp_path, status="REVIEW", phase="C-review")


@pytest.mark.parametrize("include", [False, True])
def test_choice_is_bound_to_training_receipt(tmp_path, include):
    parent = _development(tmp_path)
    digest = sha(tmp_path / "decision.json")
    choice = tmp_path / "c-choice.json"
    write(choice, dict(include_c=include, decision_sha256=digest))
    stages = ["A", "B"] + (["P", "C"] if include else [])
    main = tmp_path / "rq2-main"
    for stage in stages:
        write(
            main / "runs" / next(specs(stage))["id"] / "done.json",
            dict(stats={"private": "private"}),
        )
    training = _receipt(
        main,
        "confirmation",
        {"warm.csv": {}, "controls.json": {}},
        parent=parent,
        stages=stages,
        decision_sha256=digest,
        choice_sha256=sha(choice),
        tau=15000,
        wd=0.1,
    )
    _receipt(tmp_path / "rq2-score", "score", {n: {} for n in SCORES}, parent=training)
    with ZipFile(package_formal(tmp_path, status="COMPLETE", phase="score")) as z:
        status = json.loads(z.read("status.json"))
        assert status["include_c"] is include and status["choice_sha256"] == sha(choice)
        assert z.read("c-choice.json") == choice.read_bytes()
        assert (b"P01" in z.read("main/jobs.csv")) is include
        assert (b"C01" in z.read("main/jobs.csv")) is include
        assert b"private" not in z.read("main/jobs.csv")
    write(choice, dict(include_c=not include, decision_sha256=digest))
    with pytest.raises(ValueError, match="roster"):
        package_formal(tmp_path, status="COMPLETE", phase="score")
    write(choice, dict(include_c=include, decision_sha256="0" * 64))
    with pytest.raises(ValueError, match="stale decision"):
        package_formal(tmp_path, status="COMPLETE", phase="score")
