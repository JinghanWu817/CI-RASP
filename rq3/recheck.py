"""Read-only replay of the sealed 32k-flex calibration, with no inference fallback."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import controller, delivery, engine, models, smoke, workflow as wf
from .models import CHECKPOINTS, HERE, OUTPUT_CAP, ROOT, SETTINGS, STUDY

SOURCE_STUDY = "a11ceb7fa002c0e53c2dee9de1ecdebc5facf3be9004d7d1402d25b42f82483e"
SOURCE_ZIP = "cee7a501c88948612ebb495199f4d99b4b476587c6bc53380b4f9ba751c97949"


def plan():
    return dict(
        source="rq3-32k-flex",
        source_study=SOURCE_STUDY,
        review_sha256=SOURCE_ZIP,
        calibration_rows=sum(sum(s.counts(True).values()) for s in SETTINGS.values()),
        logical_shards=sum(s.shards for s in SETTINGS.values()),
        new_calibration_calls=0,
        evaluation_calls=models.plan()["requests"]["test"],
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _safe(path):
    require(path.resolve() == path and path.is_file(), "Missing or linked source file")
    return path


def _source_file(root, step, child):
    path = _safe(root / child)
    marker = wf.load(_safe(root / (step + ".done")))
    require(
        marker == dict(study=SOURCE_STUDY, sha256=wf.file_hash(path)),
        f"Source {step} seal mismatch",
    )
    return path


def assets_for(old, work=None):
    """Resolve the original snapshot location before making any new directories."""
    require(
        old.is_absolute()
        and old.resolve() == old
        and old.is_dir()
        and not old.is_relative_to(ROOT),
        "Expected an absolute calibration workspace",
    )
    identity = wf.load(_safe(old / "run.json"))
    require(
        identity["study"] == SOURCE_STUDY and identity["workdir"] == str(old),
        "Expected the original rq3-32k-flex work directory",
    )
    assets = Path(identity["assets"])
    require(
        assets.is_absolute()
        and assets.resolve() == assets
        and assets.is_dir()
        and not assets.is_relative_to(old)
        and not old.is_relative_to(assets),
        "Expected the separate original model workspace",
    )
    if work is not None:
        for source in (old, assets):
            require(
                not work.resolve().is_relative_to(source)
                and not source.is_relative_to(work.resolve()),
                "Use separate calibration, asset and destination workspaces",
            )
    return assets


@contextmanager
def locked(old):
    """Never create or update a file in the evidence directory."""
    assets_for(old)
    with _safe(old / ".rq3.lock").open("rb") as f, _safe(old / "study/.controller").open("rb") as g:
        for lock in (f, g):
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield


def _shards(name):
    return [f"calibration-all-{name}-{OUTPUT_CAP}-{i}.jsonl" for i in range(SETTINGS[name].shards)]


def _check_tokens(meta, rows_by_name):
    from .tokens import encode

    for key in CHECKPOINTS:
        tok = wf.local_tokenizer(meta["models"][key]["path"])
        require(engine.sha(tok.get_chat_template()) == meta["templates"][key], "Template mismatch")
        for name, setting in SETTINGS.items():
            if setting.key != key:
                continue
            for row in rows_by_name[name]:
                msg, body = models.messages(row)
                ids, _ = encode(tok, msg, body, row, setting.template, match_only=True)
                require(
                    len(ids) == row["L"] and engine.sha(list(ids)) == row["ids_sha256"],
                    f"Prompt mismatch for {name}",
                )


def _join(part, path):
    """Use the original request signatures. No comparison with the answer key."""
    require(
        not any(path.with_suffix(ext).exists() for ext in (".invalid", ".pending")),
        "Unresolved calibration shard",
    )
    # The archived 32k run had no retry. Preserve its shard ownership and order.
    for req, line in zip(part, wf.read_rows(path), strict=True):
        require(
            line["id"] == req["id"]
            and type(line["attempt"]) is int
            and line["attempt"] == 1
            and line["error"] is None
            and type(line["batch_size"]) is int
            and line["batch_size"] > 0
            and line["result"] is not None
            and line["result"]["batch_size"] == line["batch_size"]
            and line["result"]["batch_seconds"] == line["wall"],
            "Invalid source shard order, attempt or timing",
        )
    attempts, results, charges, untimed = engine._read([path], engine._expected(part))
    require(len(results) == len(part) and not untimed, "Missing calibration receipts")
    for req in part:
        uid = req["id"]
        r = results[uid]
        require(
            r
            and attempts[uid] == 1
            and not (r.keys() & req.keys())
            and type(r["I"]) is int
            and r["I"] == req["L"] > 0
            and type(r["O"]) is int
            and 0 <= r["O"] <= OUTPUT_CAP
            and type(r["U"]) is int
            and r["U"] == r["I"] + r["O"]
            and type(r["refusal"]) is bool
            and "thought_start" in r
            and "T" in r,
            "Malformed or conflicting calibration receipt",
        )
        yield dict(
            req, **r, attempts=attempts[uid], all_attempt_seconds=charges[uid], timing_complete=True
        )


def replay(folder, meta):
    """Reconstruct the source decisions first, then apply the amendment to the same rows."""
    inputs, joined = {}, {}
    for name, setting in SETTINGS.items():
        filename = f"calibration-{name}.jsonl"
        rows = list(wf.read_rows(folder / filename))
        counts = setting.counts(True, trees=meta["ncbi_trees"])
        require(
            Counter(r["panel"] for r in rows) == counts
            and all(
                r["setting"] == name
                and r["split"] == "calibration"
                and wf.identity(r, name) == (r["id"], r["seed"])
                for r in rows
            ),
            f"Unexpected calibration allocation or seed for {name}",
        )
        require(
            dict(n=len(rows), max_length=max(r["L"] for r in rows)) == meta["sizes"][filename],
            f"Input sizes changed for {name}",
        )
        inputs[name] = controller.schedule(rows, tuple(counts))
    wf.validate_matrix([r for group in inputs.values() for r in group], True, meta["ncbi_trees"])
    _check_tokens(meta, inputs)

    exceptions = Counter()
    for name, rows in inputs.items():
        setting = SETTINGS[name]
        pieces = engine.distribute(rows, setting.shards)
        indexed = {
            r["id"]: r
            for part, filename in zip(pieces, _shards(name), strict=True)
            for r in _join(part, folder / filename)
        }
        # Restore the original summation order, including throughput and timing fields.
        joined[name] = [indexed[r["id"]] for r in rows]
        for r in joined[name]:
            if models.prior_exception(setting, r):
                exceptions[name] += 1

    old, new = {}, {}
    for key in CHECKPOINTS:
        batch = {n: g for n, g in joined.items() if SETTINGS[n].key == key}
        metrics = {n: controller.technical(g) for n, g in batch.items()}
        old[key] = dict(
            decision=models.decision(batch, OUTPUT_CAP, allow_prior_exception=False),
            cap=OUTPUT_CAP,
            rounds={str(OUTPUT_CAP): metrics},
        )
        new[key] = dict(old[key], decision=models.decision(batch, OUTPUT_CAP))
    return old, new, dict(exceptions)


@dataclass
class Review:
    root: Path
    environment: dict
    meta: dict
    source: dict
    weights: dict
    summary: dict

    def install(self, folder, study):
        """Publish byte-identical input/receipt files and two new, linked manifests."""
        meta = dict(self.meta, inputs=dict(self.meta["inputs"], source=study))
        if not folder.exists():
            with TemporaryDirectory(dir=folder.parent) as tmp:
                staged = Path(tmp) / "study"
                staged.mkdir(mode=0o700)
                for group in (meta["inputs"], self.source["receipts"]):
                    for name in group["files"]:
                        shutil.copyfile(_safe(self.root / "study" / name), staged / name)
                    wf.verify(staged, group, group["source"])
                wf.save(staged / "input.json", meta)
                wf.save(staged / "calibration.json", self.calibration(staged))
                staged.rename(folder)
        require(
            wf.load(_safe(folder / "input.json")) == meta
            and wf.load(_safe(folder / "calibration.json")) == self.calibration(folder),
            "Changed imported input or calibration",
        )
        for ext in ("pending", "invalid"):
            require(not any(folder.glob(f"calibration*.{ext}")), "Incomplete imported shard")
        wf.verify(folder, meta["inputs"], study)
        wf.verify(folder, self.source["receipts"], self.source["receipts"]["source"])

    def calibration(self, folder):
        return dict(
            decision="PASS",
            hardware=self.source["hardware"],
            weights=self.weights,
            receipts=dict(self.source["receipts"], source=wf.file_hash(folder / "input.json")),
            readjudication=self.summary,
        )


def _evidence(old):
    archive = _safe(old / "rq3-REVIEW.zip")
    _safe(archive.with_suffix(".zip.sha256"))
    require(wf.file_hash(archive) == SOURCE_ZIP, "Unexpected REVIEW archive")
    delivery.verify_package(archive)
    with ZipFile(archive) as z:
        status = json.loads(z.read("status.json"))
        require(
            status
            == dict(
                status="REVIEW",
                stage="calibrate",
                failure=None,
                study=SOURCE_STUDY,
                rq2=STUDY["rq2"],
            ),
            "Expected a closed 32k calibration REVIEW",
        )
        return json.loads(z.read("technical.json"))


def audit(old):
    """Verify sealed inputs, original decisions and the published aggregate evidence."""
    from .automatic import _compare_inputs, _reuse_registry

    assets = assets_for(old)
    folder = old / "study"
    require(
        not any(folder.glob("evaluation*"))
        and not any((old / p).exists() for p in ("evaluate.done", "report.done", "complete.json"))
        and not any((folder / p).exists() for p in ("report.json", "results.json", "summary.md")),
        "Evaluation already started in the source",
    )
    evidence = _evidence(old)
    env = wf.load(_safe(old / "environment.json"))
    require(
        env == evidence["environment"] and wf.versions() == env["versions"],
        "Restore the exact calibration environment",
    )
    hardware = {k: env[k] for k in ("family", "cuda")}
    registry = wf.load(_source_file(old, "download", "registry.json"))
    require(
        registry == _reuse_registry(assets)
        and {k: m["sha256"] for k, m in registry.items()} == evidence["model_sha256"]
        and {k: m["revision"] for k, m in registry.items()} == evidence["revisions"],
        "Source model mismatch",
    )
    _source_file(old, "smoke", "smoke/smoke.json")
    prior_smoke = smoke.verified_report(
        old / "smoke",
        dict(
            kind="synthetic",
            study=SOURCE_STUDY,
            hardware=hardware,
            versions=env["versions"],
            snapshots=evidence["model_sha256"],
            widths={k: m["width"] for k, m in registry.items()},
        ),
    )
    widths = prior_smoke["effective_widths"]
    require(
        prior_smoke["decision"] == "PASS"
        and widths == evidence["engine_widths"]
        and evidence["smoke"]["decision"] == "PASS"
        and delivery.smoke_summary(prior_smoke) == evidence["smoke"]["replicas"]
        and evidence["output_cap"] == OUTPUT_CAP,
        "Unverified original smoke or budget",
    )
    src = _source_file(old, "prepare", "study/input.json")
    meta = wf.load(src)
    expected = {f"{split}-{s}.jsonl" for s in SETTINGS for split in ("calibration", "test")}
    require(
        set(meta["sizes"]) == expected
        and meta["sizes"] == evidence["inputs"]["sizes"]
        and set(meta["inputs"]["files"])
        == expected | {"taxonomy.json", "support.json", "calibration-audit.json", "test-audit.json"}
        and meta["ncbi_trees"] == evidence["inputs"]["trees"]
        and meta["exclusions"] == wf.file_hash(HERE / "exclusions.json")
        and meta["versions"] == env["versions"]
        and meta["models"]
        == wf.load(_safe(old / "execution.json"))
        == {k: dict(m, engine_width=widths[k]) for k, m in registry.items()},
        "Original input roster or model mismatch",
    )
    wf.verify(folder, meta["inputs"], SOURCE_STUDY)
    require(_compare_inputs(assets, meta) == "verified", "Earlier input digest unavailable")
    calpath = _source_file(old, "calibrate", "study/calibration.json")
    cal = wf.load(calpath)
    manifest_hash = wf.file_hash(src)
    require(
        wf.load(_safe(folder / "calibration-identity.json"))
        == dict(inputs=manifest_hash, hardware=hardware)
        and cal["hardware"] == hardware
        and not controller.validate_calibration(cal),
        "Source calibration identity or decision mismatch",
    )
    shards = {p for s in SETTINGS for p in _shards(s)}
    require(
        set(cal["receipts"]["files"]) == shards
        and {p.name for p in folder.glob("calibration-all-*.jsonl")} == shards
        and not any(folder.glob("calibration*.pending"))
        and not any(folder.glob("calibration*.invalid")),
        "Incomplete calibration roster",
    )
    wf.verify(folder, cal["receipts"], manifest_hash)
    legacy, revised, exceptions = replay(folder, meta)
    require(
        legacy == cal["weights"] and delivery.calibration_summary(cal) == evidence["calibration"],
        "Replay disagrees with the original decisions or technical summary",
    )
    # Eligibility is defined by receipt contents, independently of model identity.
    # The pinned ZIP also fixes the counts for this particular historical migration.
    require(
        exceptions
        and sum(exceptions.values())
        == sum(
            v["unexpected"] for w in legacy.values() for v in w["rounds"][str(OUTPUT_CAP)].values()
        )
        and controller.validate_calibration(dict(weights=revised, decision="PASS")),
        "Other calibration issues still require review",
    )
    summary = dict(
        **plan(),
        source_input_sha256=manifest_hash,
        source_calibration_sha256=wf.file_hash(calpath),
        source_smoke_sha256=wf.file_hash(old / "smoke/smoke.json"),
        shard_manifest_sha256=engine.sha(cal["receipts"]["files"]),
        source_decision=cal["decision"],
        decision="PASS",
        original={k: w["decision"] for k, w in legacy.items()},
        revised={k: w["decision"] for k, w in revised.items()},
        invalid_prior_channels=exceptions,
    )
    return Review(old, env, meta, cal, revised, summary)
