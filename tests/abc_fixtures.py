"""Small synthetic measurements and local receipts. Never create study data."""

import json
from ci_rasp import study
from ci_rasp.matrix import jobs
from ci_rasp.scoring import FORMATS, frames
from ci_rasp.storage import fingerprint, sha, write


def artificial_phase(
    folder,
    bankdir,
    approval,
    devices,
    label,
    wd=None,
    tau=None,
    *,
    warm_only=False,
    eligible=True,
    retained=True,
    floor=7600,
    parent=7600,
):
    tasks = list(jobs(label, wd, tau))
    rows = []
    for job in tasks:
        job["signature"] = fingerprint([job, sha(bankdir / "manifest.json"), approval["release"]])
        run = folder / "runs" / job["id"]
        run.mkdir(exist_ok=True, parents=True)
        (run / "job.json").write_text(json.dumps(job))
        raw = {"stage1.pt": "a" * 64}

        def emit(key, obj):
            file = run / key
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text(json.dumps(obj, sort_keys=True))
            raw[key] = sha(file)

        mix = job["fmt"] == "mix"
        active = FORMATS if mix else (job["fmt"],)
        step = 2000 if job["mode"] == "dynamic" and eligible else job["warm_steps"]
        n = 7600 if eligible else 7000
        if label == "V" and job["fmt"] == "N" and job["block"] == 0:
            n = floor

        def scores(k):
            return dict(
                hits=k,
                views=1000,
                bind=k / 8000,
                questions=8000,
                src=1,
                dst=k / 8000,
                binding_ce=0.25,
            )

        panel = {f: scores(parent if label == "VP" and f == "MD" else n) for f in active}
        minimum = min(r["bind"] for r in panel.values())
        for t in range(1000, step + 1, 1000):
            streak = t // 1000 if minimum >= 0.95 else 0
            emit(
                f"gates/{t:06d}.json",
                dict(
                    step=t,
                    formats=panel,
                    dv=panel,
                    probe=panel,
                    minimum=minimum,
                    streak=streak,
                    passed=streak >= 2,
                ),
            )
        cap = 0 if warm_only else job["joint_steps"]
        stats = dict(
            job=job["id"],
            gate_step=step,
            gate_min=minimum,
            gate_rates={f: v["bind"] for f, v in panel.items()},
            gate_status="PASS" if minimum >= 0.95 else "BELOW_GATE_FIXED",
            stage1_sha256="a" * 64,
            joint_steps=cap,
            wall_seconds=1,
        )
        if cap:
            for t in range(0, cap + 1, 2000) if mix else frames():
                full = t % 8000 == 0
                jpanel = dict.fromkeys(active, dict(views=320, J=0.0))
                emit(
                    f"frames/{t:06d}.json",
                    dict(
                        step=t,
                        matched_full=full,
                        dev4=jpanel,
                        fresh=jpanel,
                        controls={},
                        matched=dict.fromkeys(active, dict(views=2000 if full else 160, bind=1.0)),
                        dv=dict.fromkeys(active, scores(7600 if retained else 7400)),
                    ),
                )
        (run / ("warm-done.json" if warm_only else "done.json")).write_text(
            json.dumps(dict(signature=job["signature"], stats=stats, snapshots=raw))
        )
        rows.append((job, stats))
    write(folder / f"{label}-jobs.json", tasks)
    return rows


def simulate(monkeypatch, events, options):
    def fake_prepare(bankdir, phase, seed):
        assert phase == "development"
        events.append("banks")
        write(bankdir / "manifest.json", {"fixture": True})

    def run(*args, **kw):
        label = args[4]
        events.append("V-warm" if kw.get("warm_only") else label)
        return artificial_phase(
            *args,
            **kw,
            eligible=options.get("W", True),
            retained=options.get("V", True),
            floor=options.get("floor", 7600),
            parent=options.get("parent", 7600),
        )

    monkeypatch.setattr(study, "prepare", fake_prepare)
    monkeypatch.setattr(study, "split", lambda _: ({}, {"fixture": True}))
    monkeypatch.setattr(study, "_run_phase", run)
