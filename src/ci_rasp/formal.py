"""One lab allocation for W, V, conditional RQ2 training and independent scoring."""

from argparse import Namespace
from pathlib import Path
import shutil
import sys
from time import monotonic

from . import evaluation, gates, round1, seal, study
from .formal_report import package_formal
from .policy import ROOT, release_id
from .storage import exclusive, identity, read, sha, write

RUNS = {"development": "rq2-dev", "confirmation": "rq2-main", "score": "rq2-score"}


def _space(root):
    # Allow for existing checkpoints on a restart. The scheduler's per-user quota
    # must also cover these files, even when the shared filesystem reports more.
    saved = sum(
        p.stat().st_size
        for name in ("rq2-dev", "rq2-main")
        for p in (root / name / "runs").glob("*/**/*.pt")
    )
    if shutil.disk_usage(root).free < max(16 * 2**30, 300 * 2**30 - saved):
        raise RuntimeError("Reserve 300 GiB for RQ2, with 16 GiB still free on resume")


def _phase(root, release, stage, source=None, **fields):
    approval = root / f".{RUNS[stage]}.approval.json"
    if source is not None:
        fields["upstream"] = sha(source / "complete.json")
    identity(
        approval, dict(approved=True, stage=stage, run_id=RUNS[stage], release=release, **fields)
    )
    return Namespace(workdir=root, stage=stage, source=source, approval=approval, gpus=4)


def _publish(root, status, phase, reason=None):
    path = package_formal(root, status=status, phase=phase, reason=reason)
    print(f"RQ2 {status} | {phase}\n{path}\n{path}.sha256\nSHA256 {sha(path)}", flush=True)
    return path


def _run(root, release):
    dev, main, score = (root / name for name in RUNS.values())
    record = root / "decision.json"
    status = root / "progress.json"
    start = monotonic()
    previous = read(status) if status.exists() else {}
    elapsed = previous.get("wall_seconds", 0)
    report = dict(release=release, attempt=previous.get("attempt", 0) + 1, phase="start")

    def mark(phase):
        round1._check_release(release)
        report.update(phase=phase, wall_seconds=elapsed + monotonic() - start)
        write(status, {k: report[k] for k in ("phase", "attempt", "release", "wall_seconds")})
        if "offline" in report:
            write(dev / "preflight.json", report)
        print(f"RQ2 | {phase}", flush=True)

    def finish(outcome, phase, reason=None):
        mark(phase)
        path = _publish(root, outcome, phase, reason)
        write(status, dict(read(status), outcome=outcome, archive=path.name))
        return path

    try:
        mark("check")
        # A scientific stop is terminal for this frozen run. Repackaging does
        # not trigger a second attempt at W or V, even under scheduler requeue.
        if record.exists() and read(record)["approved"] is False:
            if main.exists() or score.exists():
                raise ValueError("Formal output found after a rejected decision")
            return finish("REVIEW", "gate", "W or V did not qualify. Review decision.json.")
        if (score / "complete.json").exists():
            return finish("COMPLETE", "archive")
        if not record.exists() and (main.exists() or score.exists()):
            raise ValueError("Missing W/V decision for an existing formal run")
        if score.exists() and not (main / "complete.json").is_file():
            raise ValueError("Independent scoring requires completed training")
        mark("storage")
        _space(root)
        dev_args = _phase(root, release, "development")
        approval, folder = study.start(dev_args, "development")
        with exclusive(folder / ".controller"):
            gpus = round1.preflight(folder, report, mark)
            mark("development")
            if not (dev / "complete.json").exists():
                try:
                    study._development(folder, approval, gpus, mark)
                except study.WarmupFailed:
                    identity(
                        record,
                        dict(
                            release=release,
                            approved=False,
                            wd=None,
                            checks={"warm": False},
                            reasons=["warm"],
                        ),
                    )
                    return finish(
                        "REVIEW", "W", "Neither warm-up setting qualified. V was skipped."
                    )
            mark("promotion")
            decision = dict(gates.decide(dev), release=release)
            identity(record, decision)
        if decision["approved"] is not True:
            return finish("REVIEW", "V", "V missed a required threshold. Review decision.json.")

        mark("confirmation")
        main_args = _phase(
            root,
            release,
            "confirmation",
            dev,
            wd=decision["wd"],
            ablation=False,
            decision_sha256=sha(record),
        )
        study.train(main_args, decision=decision, mark=mark)

        # No score approval or independent bank exists on a fresh run until
        # every paired job, snapshot and sidecar has passed this audit.
        mark("checkpoint-audit")
        training_digest = sha(main / "complete.json")
        seal.verify_training(dev, main, decision)
        mark("independent-score")
        score_args = _phase(root, release, "score", main, decision_sha256=sha(record))
        evaluation.run(score_args, verified_digest=training_digest)
        return finish("COMPLETE", "archive")
    except (Exception, KeyboardInterrupt) as exc:
        phase = report["phase"]
        try:
            reason = f"{phase} stopped ({type(exc).__name__}). See the private job log."
            if dev.exists() and "offline" in report:
                write(dev / "preflight.json", report)
            path = _publish(root, "STOPPED", phase, reason)
            write(
                status,
                dict(
                    phase=phase,
                    release=release,
                    attempt=report["attempt"],
                    wall_seconds=elapsed + monotonic() - start,
                    outcome="STOPPED",
                    archive=path.name,
                ),
            )
        except Exception as error:
            print(f"Could not package diagnostics: {error}", file=sys.stderr, flush=True)
        raise


def launch(args):
    """The lab operator grants a single conditional authorization for A/B and score."""
    if args.approve_rq2 is not True:
        raise PermissionError("RQ2 requires --approve-rq2")
    root = Path(args.workdir).resolve()
    if not args.workdir.is_absolute() or root.is_relative_to(ROOT):
        raise ValueError("Choose a private absolute workdir outside Git")
    release = release_id()
    round1._check_release(release)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = root / "rq2.json"
    paths = [root / name for name in RUNS.values()] + [
        root / f".{name}.approval.json" for name in RUNS.values()
    ]
    paths += [root / "decision.json", root / "progress.json"]
    if any(p.is_symlink() for p in [marker, root / ".rq2.lock", *paths]):
        raise ValueError("Use a dedicated directory without redirected run paths")
    with exclusive(root / ".rq2.lock"):
        if not marker.exists() and any(p.exists() for p in paths):
            raise ValueError("Unidentified results. Choose a fresh RQ2 workdir.")
        identity(
            marker, dict(release=release, approved=True, stages=["W", "V", "A", "B", "score"])
        )
        return _run(root, release)
