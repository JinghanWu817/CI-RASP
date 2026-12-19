"""One explicitly approved four-GPU RQ2 run, including independent scoring."""

from argparse import Namespace
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import shutil
import sys
from time import monotonic

from . import evaluation, round1, seal, study
from .formal_report import package_formal
from .policy import ROOT, release_id, study as config
from .storage import exclusive, identity, read, sha, write

RUNS = {"confirmation": "rq2-main", "score": "rq2-score"}


def _space(root):
    saved = sum(p.stat().st_size for p in (root / "rq2-main/runs").glob("*/**/*.pt"))
    if shutil.disk_usage(root).free < max(16 * 2**30, 320 * 2**30 - saved):
        raise RuntimeError("Reserve 320 GiB for RQ2, with 16 GiB still free on resume")

    # The archive uses hard links for no-clobber publication. Verify the actual
    # work volume before allocating any training jobs, not at the end of scoring.
    with TemporaryDirectory(dir=root) as tmp:
        src, dst = Path(tmp) / "probe", Path(tmp) / "linked"
        write(src, {"revision": 1})
        try:
            os.link(src, dst)
            write(src, {"revision": 2})
            if read(dst) != {"revision": 1} or read(src) != {"revision": 2}:
                raise RuntimeError("Atomic replacement did not preserve the prior version")
        except OSError as exc:
            raise RuntimeError("WORK must support hard links and atomic replacement") from exc


@contextmanager
def _heartbeat(tick, interval=60):
    """Persist controller uptime during long phases, including before a scheduler kill."""
    stop = Event()

    def pulse():
        while not stop.wait(interval):
            try:
                tick()
            except OSError as exc:
                print(f"Progress update failed: {exc}", file=sys.stderr, flush=True)
                return

    thread = Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _phase(root, release, stage, source=None, **fields):
    approval = root / f".{RUNS[stage]}.approval.json"
    if source is not None:
        fields["upstream"] = sha(source / "complete.json")
    identity(
        approval, dict(approved=True, stage=stage, run_id=RUNS[stage], release=release, **fields)
    )
    return Namespace(workdir=root, stage=stage, source=source, approval=approval, gpus=4)


def _run(root, release):
    main, score = (root / name for name in RUNS.values())
    status = root / "progress.json"
    previous = read(status) if status.exists() else {}
    elapsed = previous.get("wall_seconds", 0)
    start = monotonic()
    report = dict(release=release, attempt=previous.get("attempt", 0) + 1, phase="start")

    lock = Lock()

    def persist(phase=None):
        with lock:
            if phase is not None:
                report["phase"] = phase
            report["wall_seconds"] = elapsed + monotonic() - start
            write(status, {k: report[k] for k in ("phase", "attempt", "release", "wall_seconds")})

    def mark(phase):
        round1._check_release(release)
        persist(phase)
        if "offline" in report:
            write(root / "preflight.json", report)
        print(f"RQ2 | {phase}", flush=True)

    def publish(outcome, reason=None):
        path = package_formal(root, status=outcome, phase=report["phase"], reason=reason)
        write(status, dict(read(status), outcome=outcome, archive=path.name))
        print(f"RQ2 {outcome}\n{path}\n{path}.sha256\nSHA256 {sha(path)}", flush=True)
        return path

    try:
        mark("check")
        if score.exists() and not (main / "complete.json").is_file():
            raise ValueError("Scoring directory without completed training")
        if (score / "complete.json").is_file():
            mark("archive")
            return publish("COMPLETE")
        mark("storage")
        _space(root)
        with _heartbeat(persist):
            gpus = round1.preflight(root, report, mark)
            mark("train")
            cfg = config()
            args = _phase(
                root,
                release,
                "confirmation",
                wd=cfg["binding_design"]["wd"],
                tau=cfg["warm_steps"],
            )
            study.train(args, gpus, mark)
            mark("checkpoint-audit")
            training_digest = seal.verify_training(main)
            mark("independent-score")
            args = _phase(root, release, "score", main)
            evaluation.run(args, verified_digest=training_digest)
        mark("archive")
        return publish("COMPLETE")
    except (Exception, KeyboardInterrupt) as exc:
        try:
            persist()
            if "offline" in report:
                write(root / "preflight.json", report)
            publish(
                "STOPPED",
                f"{report['phase']} stopped ({type(exc).__name__}). See the private job log.",
            )
        except Exception as error:
            print(f"Could not package diagnostics: {error}", file=sys.stderr, flush=True)
        raise


def launch(args):
    if args.approve_rq2 is not True:
        raise PermissionError("RQ2 requires an explicit --approve-rq2")
    root = Path(args.workdir).resolve()
    if not args.workdir.is_absolute() or root.is_relative_to(ROOT):
        raise ValueError("Choose a private absolute workdir outside Git")
    release = release_id()
    round1._check_release(release)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = root / "rq2.json"
    paths = [
        root / p
        for p in (
            *RUNS.values(),
            "progress.json",
            "environment.json",
            "preflight.json",
            "rq2-dev",
            "decision.json",
            "c-choice.json",
        )
    ]
    paths += [root / f".{name}.approval.json" for name in RUNS.values()]
    if any(p.is_symlink() for p in [marker, root / ".rq2.lock", *paths]):
        raise ValueError("Use a directory without redirected run paths")
    with exclusive(root / ".rq2.lock"):
        if not marker.exists() and any(p.exists() for p in paths):
            raise ValueError("Choose a fresh RQ2 workdir")
        identity(marker, dict(release=release, stages=["P", "A", "B", "score"]))
        return _run(root, release)
