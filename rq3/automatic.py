"""One authorized B1 run, with immutable inputs, resumable shards and a private return ZIP."""

import fcntl
import os
import re
import signal
import tempfile
import time
from pathlib import Path

from . import controller, delivery, smoke, workflow
from .engine import sha
from .models import CHECKPOINTS, HERE, ROOT, SETTINGS, STUDY
from .workflow import file_hash, load, save, verify


class Review(Exception):
    """A completed gate requires a scientific or technical decision."""


def _authorize(work, approved):
    if not approved:
        raise PermissionError("The full RQ3 pipeline requires --approve-rq3")
    smoke._authorize_auto()
    if not work.is_absolute() or work.is_symlink() or work.resolve().is_relative_to(ROOT):
        raise PermissionError("Use an absolute private work directory outside the checkout")


def _history():
    from . import exclusions

    archive = os.environ.get("RQ2_WORKDIR")
    return exclusions.verify_archive(Path(archive)) if archive else exclusions.verify()


def _same(path, value):
    if path.is_symlink():
        raise ValueError("Unexpected checkpoint link")
    if not path.exists():
        save(path, value)
    elif load(path) != value:
        raise ValueError("Inconsistent checkpoint identity")


def _error(exc):
    # Exceptions from networks, paths and model workers can contain secrets.
    # Record only a local source coordinate and a controlled diagnostic code.
    from .upstream import UpstreamError

    code = exc.code if isinstance(exc, (UpstreamError, controller.WorkerFailure)) else None
    if type(code) is not str or not re.fullmatch("[A-Z][A-Z_0-9]{1,63}", code):
        code = type(exc).__name__
    frame = exc.__traceback__
    where = None
    while frame:
        path = Path(frame.tb_frame.f_code.co_filename)
        if path.parent == HERE:
            where = f"{path.name}:{frame.tb_lineno}"
        frame = frame.tb_next
    return {"code": code, "where": where}


def _inputs(work, registry, exclusions, archive, folder):
    """Publish all prompts or none, even after a job is preempted during rendering."""
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            staging = Path(tmp) / "study"
            workflow.prepare(
                staging,
                dict(
                    registry=str(registry),
                    registry_sha256=file_hash(registry),
                    exclusions=str(exclusions),
                    exclusions_sha256=file_hash(exclusions),
                    ncbi_zip=str(archive),
                ),
            )
            controller._inputs(staging)
            staging.rename(folder)
    data = controller._inputs(folder)
    if (
        data["exclusions"] != file_hash(exclusions)
        or data["models"] != load(registry)
        or data["versions"] != workflow.versions()
    ):
        raise ValueError("Input registry, exclusions or environment changed")
    return data


def _phase(folder, calibration, hardware):
    dest = folder / ("calibration.json" if calibration else "evaluation.json")
    if not dest.exists():
        controller.run(folder, calibration=calibration)
    status = load(dest)
    src = file_hash(folder / "input.json")
    if not calibration:
        src = sha([src, file_hash(folder / "calibration.json")])
    verify(folder, status["receipts"], src)
    if status["hardware"] != hardware:
        raise ValueError("Phase hardware mismatch")
    if calibration:
        checks = status["weights"]
        if set(checks) != set(CHECKPOINTS):
            raise ValueError("Missing checkpoint decision")
        for key, w in checks.items():
            caps = {4096: {"4096"}, 8192: {"4096", "8192"}}
            names = {s.name for s in SETTINGS.values() if s.key == key}
            if (
                set(w["rounds"]) != caps[w["cap"]]
                or any(set(rows) != names for rows in w["rounds"].values())
                or w["decision"] not in {"REVIEW", "PASS"}
            ):
                raise ValueError("Incomplete calibration rounds")
        passed = all(w["decision"] == "PASS" for w in checks.values())
        if status["decision"] != ("PASS" if passed else "REVIEW"):
            raise ValueError("Inconsistent calibration gate")
    elif status["decision"] != "COMPLETE" or set(status["weights"]) != {
        f"{label}/{name}" for label, tasks in controller.phases() for name in tasks
    }:
        raise ValueError("Incomplete evaluation")
    return status


class Pipeline:
    def __init__(self, work, study):
        self.work, self.study = work, study
        self.stage = "preflight"
        self.events = []
        self.technical = {}
        self.tick = time.monotonic()

    def event(self, verb):
        seconds = round(time.monotonic() - self.tick, 3)
        self.events.append(dict(stage=self.stage, event=verb, seconds=seconds))
        print(f"[RQ3] {self.stage} {verb} ({seconds:.1f}s)", flush=True)

    def start(self, stage):
        self.tick = time.monotonic()
        self.stage = stage
        self.event("begin")

    def checked(self, path, reused):
        # Anchor summaries separately from their sealed input/receipt lists.
        _same(
            self.work / (self.stage + ".done"), dict(study=self.study, sha256=file_hash(path))
        )
        self.event("reused" if reused else "verified")

    def process(self):
        from . import upstream

        work = self.work
        folder = work / "study"
        registry = work / "registry.json"
        probe = work / "smoke" / "smoke.json"
        self.start("preflight")
        self.technical["exclusions"] = _history()
        for path in (folder, registry, work / "assets", work / "smoke"):
            if path.is_symlink():
                raise ValueError("Linked workspace component")
        for step, output in (
            ("download", registry),
            ("smoke", probe),
            ("prepare", folder / "input.json"),
            ("calibrate", folder / "calibration.json"),
            ("evaluate", folder / "evaluation.json"),
            ("report", folder / "report.json"),
        ):
            marker = work / (step + ".done")
            if marker.exists():
                _same(marker, dict(study=self.study, sha256=file_hash(output)))
        # A completed inference allocation can finish the CPU report offline.
        needs_gpu = not (folder / "evaluation.json").exists()
        if needs_gpu:
            env = upstream.preflight(work, local=registry.exists())
            stable = {k: env[k] for k in ("family", "cuda", "versions")}
            _same(work / "environment.json", stable)
            self.technical["preflight"] = {
                k: env[k]
                for k in (
                    "free_bytes",
                    "download_bytes",
                    "reserve_bytes",
                    "language_model_only",
                    "driver",
                    "hub_access",
                    "hub_auth",
                )
                if k in env
            }
        else:
            stable = load(work / "environment.json")
        self.technical["environment"] = stable
        hardware = {k: stable[k] for k in ("family", "cuda")}
        self.event("verified")

        self.start("download")
        reused = registry.exists()
        try:
            if not reused:
                models = upstream.download(work)
                save(registry, models)
        finally:
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
        models = load(registry)
        revisions = {k: row["revision"] for k, row in upstream.pins().items()}
        if {k: row["revision"] for k, row in models.items()} != revisions:
            raise ValueError("Checkpoint revision mismatch")
        self.technical["revisions"] = revisions
        self.technical["model_sha256"] = {k: m["sha256"] for k, m in models.items()}
        self.checked(registry, reused)

        self.start("smoke")
        reused = probe.exists()
        if not reused:
            smoke.run_auto(probe.parent, models)
        report = smoke.verified_report(
            probe.parent,
            dict(
                kind="synthetic",
                study=self.study,
                hardware=hardware,
                versions=stable["versions"],
                snapshots={k: r["sha256"] for k, r in models.items()},
                widths={k: r["width"] for k, r in models.items()},
            ),
        )
        gate = smoke.decision(report)
        self.technical["smoke"] = dict(**gate, replicas=delivery.smoke_summary(report))
        self.checked(probe, reused)
        if gate["decision"] != "PASS" or report["decision"] != "PASS":
            raise Review("smoke")

        self.start("prepare")
        reused = folder.exists()
        meta = _inputs(
            work, registry, HERE / "exclusions.json", upstream.ncbi_path(work), folder
        )
        taxonomy = load(folder / "taxonomy.json")
        self.technical["inputs"] = dict(
            trees=meta["ncbi_trees"],
            selected=taxonomy["selected"],
            calibration_trees=taxonomy["calibration_trees"],
            distinct_parents=taxonomy["distinct_parents"],
            max_per_parent=taxonomy["max_per_parent"],
            sizes=meta["sizes"],
            matches_reference=taxonomy["matches_reference"],
        )
        self.checked(folder / "input.json", reused)
        if taxonomy["calibration_trees"] != 4 or meta["ncbi_trees"] != sum(
            taxonomy["selected"].values()
        ):
            raise Review("prepare")

        for stage, name in (("calibrate", "calibration"), ("evaluate", "evaluation")):
            self.start(stage)
            dest = folder / (name + ".json")
            reused = dest.exists()
            result = _phase(folder, stage == "calibrate", hardware)
            metrics = (
                delivery.calibration_summary
                if stage == "calibrate"
                else delivery.evaluation_summary
            )
            self.technical[name] = metrics(result)
            self.checked(dest, reused)
            if stage == "calibrate":
                for key, w in result["weights"].items():
                    print(
                        f"[RQ3] {key} {' -> '.join(self.technical[name][key]['transitions'])}",
                        flush=True,
                    )
            if result["decision"] == "REVIEW":
                raise Review(stage)

        self.start("report")
        dest = folder / "report.json"
        reused = dest.exists()
        if not reused:
            controller.report(folder)
        manifest = load(dest)
        if set(manifest["files"]) != {"summary.md", "results.json"}:
            raise ValueError("Unexpected report manifest")
        verify(folder, manifest, file_hash(folder / "evaluation.json"))
        self.checked(dest, reused)
        self.start("package")

    def run(self):
        outcome, failure = "COMPLETE", None
        try:
            self.process()
        except Review:
            outcome = "REVIEW"
        except (Exception, KeyboardInterrupt) as exc:
            outcome = (
                "INTERRUPTED"
                if isinstance(exc, (KeyboardInterrupt, InterruptedError))
                else "REVIEW"
            )
            failure = _error(exc)
        self.event(outcome)
        if failure and self.stage in ("smoke", "calibrate", "evaluate"):
            folder = self.work / ("smoke" if self.stage == "smoke" else "study")
            phase = "calibration" if self.stage == "calibrate" else "evaluation"
            if folder.is_dir() and not folder.is_symlink():
                if self.stage == "smoke":
                    self.technical["replica_files"] = sum(1 for _ in folder.glob("*/*.json"))
                else:
                    self.technical["shard_files"] = sum(
                        1 for _ in folder.glob(phase + "-*.jsonl")
                    )
                    self.technical["pending_batches"] = sum(
                        1 for _ in folder.glob(phase + "-*.pending")
                    )
        status = dict(
            status=outcome,
            stage=self.stage,
            failure=failure,
            study=self.study,
            rq2=STUDY["rq2"],
        )
        archive = delivery.package(self.work, status, self.technical, self.events)
        if outcome == "COMPLETE":
            _same(
                self.work / "complete.json", dict(study=self.study, sha256=file_hash(archive))
            )
        print(f"[RQ3] {archive} and {archive.name}.sha256", flush=True)
        if failure:
            print(f"[RQ3] {failure['code']} at {failure['where']}", flush=True)
        return outcome


def _stop(*_):
    raise KeyboardInterrupt


def run(work, *, approved):
    _authorize(work, approved)
    study = workflow.fingerprint()
    work = work.resolve()
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (work / ".rq3.lock").is_symlink():
        raise PermissionError("Invalid lock")
    with (work / ".rq3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = work / "run.json"
        if not identity.exists() and any(f.name != ".rq3.lock" for f in work.iterdir()):
            raise ValueError("Use a new directory or the original RQ3 workspace")
        _same(identity, dict(study=study, workdir=str(work)))
        if (work / "complete.json").exists():
            archive = work / "rq3-COMPLETE.zip"
            delivery.verify_package(archive)
            _same(work / "complete.json", dict(study=study, sha256=file_hash(archive)))
            print(f"[RQ3] Already complete. Verified {archive} and its checksum.")
            return "COMPLETE"
        handler = signal.signal(signal.SIGTERM, _stop)
        try:
            return Pipeline(work, study).run()
        finally:
            signal.signal(signal.SIGTERM, handler)
