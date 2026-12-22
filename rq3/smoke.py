"""One fixed synthetic batch per replica. No study panels, scores or phase transitions."""

import math
import re
import time
from pathlib import Path
from uuid import UUID

from ci_rasp.formats import FORMATS
from .controller import PeakMemory, _hardware, _spawn, configure_worker, technical
from .engine import IntegrityError, LocalEngine, RetryRequest, _missing, output, sha
from .models import CHECKPOINTS, ROOT, SETTINGS, STUDY, check_mode, messages
from .tokens import encode
from .workflow import (
    check_registry,
    fingerprint,
    load,
    local_tokenizer,
    save,
    sealed,
    verify,
    versions,
)

CAP = 128
VISION = frozenset({"gemma26", "gemma31", "qwen36", "qwen38", "exaone45"})


def fixture(setting, tokenizer, replica):
    """These prompts use the production grammar but have no experimental sample IDs."""
    from .ncbi import encode_name

    rows = []
    labels = [
        encode_name(x)
        for x in (
            "Alfa",
            "Alfa major",
            "v01 example",
            "Rho β",
            "Delta",
            "Delta minor",
            "Delta minor A_B.",
            "Gamma sp. [1]",
        )
    ]
    for i, fmt in enumerate(FORMATS):
        row = dict(
            setting=setting.name,
            panel="synthetic",
            fmt=fmt,
            levels=[1, 2, 3, 3, 2, 3, 4, 2],
            names=["v09", "v103", "v04", "v97", "v42", "v18", "v122", "v65"],
            src="v122",
            dst="v42" if replica % 2 == 0 else "v103",
            seed=936151 + replica,
        )
        # Both naming conditions in each lane without increasing batch width.
        if (i + replica) % 2 == 0:
            row.update(
                view="scientific",
                names=labels,
                src=labels[6],
                dst=labels[4 if replica % 2 == 0 else 1],
            )
        msg, body = messages(row)
        check_mode(
            setting,
            tokenizer.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True, **setting.template
            ),
        )
        ids, _ = encode(tokenizer, msg, body, row, setting.template, match_only=True)
        rows.append(dict(row, L=len(ids), ids_sha256=sha(list(ids))))
    return rows


def probe(rows, pipe):
    """Exercise the exact production parser and ID checks without emitting answers."""
    replies = pipe(rows)
    if len(replies) != len(rows):
        raise IntegrityError("Incomplete synthetic batch")
    records = []
    for row, reply in zip(rows, replies, strict=True):
        try:
            r = output(pipe.tokenizer, row, reply, pipe.stop_ids)
        except RetryRequest:
            r = _missing(row)
        r.update(
            fmt=row["fmt"],
            amortized_seconds=pipe.generate_seconds / len(rows),
            peak_gb=pipe.peak_gb,
        )
        records.append(r)
    result = technical(records)
    result.update(
        verified_inputs=sum(not r["missing"] for r in records),
        missing_thought_count=sum(pipe.setting.on and r["T"] is None for r in records),
        language_model_only=_text_only(pipe),
        language_model_only_requested=pipe.text_only,
        stop_ids=sorted(pipe.stop_ids),
    )
    return result


def _text_only(pipe):
    """Read back vLLM's effective multimodal config, not just the requested flag."""
    if not pipe.text_only:
        return False
    engine = getattr(pipe.llm, "llm_engine", None)
    config = getattr(pipe.llm, "model_config", None) or getattr(engine, "model_config", None)
    if config is None:
        config = getattr(getattr(engine, "vllm_config", None), "model_config", None)
    mm = getattr(config, "multimodal_config", None)
    enabled = getattr(mm, "language_model_only", None)
    limit = getattr(mm, "get_limit_per_prompt", None)
    if enabled is True and callable(limit):
        return all(limit(modality) == 0 for modality in ("image", "video", "audio"))
    return enabled


def _visible_uuids():
    """Check the child CUDA mapping against the supervisor's NVML selection."""
    import torch

    return [
        "GPU-" + str(UUID(str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")))
        for i in range(torch.cuda.device_count())
    ]


def _worker(work, name, index, devices, model):
    setting = SETTINGS[name]
    configure_worker(index, setting.tp)
    tokenizer = local_tokenizer(model["path"])
    rows = fixture(setting, tokenizer, index)
    tracker = PeakMemory(devices)
    try:
        context = max(r["L"] for r in rows) + CAP
        start = time.monotonic()
        pipe = LocalEngine(
            setting, tokenizer, model["path"], CAP, min(len(rows), model["width"]), context
        )
        pipe.monitor = tracker
        load_seconds = time.monotonic() - start
        tracker._sample()
        load_peak = tracker.peak
        result = probe(rows, pipe)
        result.update(
            name=name,
            replica=index,
            uuid=_visible_uuids(),
            cap=CAP,
            context=context,
            template_sha256=sha(tokenizer.get_chat_template()),
            load_seconds=load_seconds,
            load_peak_gib=load_peak,
            total_gib=[
                tracker.nv.nvmlDeviceGetMemoryInfo(c).total / 2**30 for c in tracker.cards
            ],
        )
        result["receipt_sha256"] = sha(result)
        save(work / f"{name}-{index}.json", result)
    finally:
        tracker.event.set()


def run(work, approval):
    """Require a dedicated smoke record, local weights, and a new external directory."""
    if (
        not work
        or not approval
        or any(
            not path.is_absolute() or path.resolve().is_relative_to(ROOT)
            for path in (work, approval)
        )
        or work.exists()
        or work.is_symlink()
    ):
        raise PermissionError(
            "Smoke requires a new work directory and dedicated external approval"
        )
    auth = load(approval)
    fields = {"stage", "approved", "workdir", "study", "license_reviewed", "models"}
    if (
        not isinstance(auth, dict)
        or set(auth) != fields
        or auth["stage"] != "smoke"
        or auth["approved"] is not True
        or auth["workdir"] != str(work.resolve())
        or auth["study"] != fingerprint()
        or auth["license_reviewed"] is not True
    ):
        raise PermissionError("Invalid synthetic preflight approval")
    return _run(work, auth["models"], resume=False)


def _authorize_auto():
    flags = ("frozen", "allow_data_generation", "allow_test_access", "allow_inference")
    if not all(STUDY["switches"].get(k) is True for k in flags):
        raise PermissionError("One-command RQ3 execution is disabled in this draft")


def run_auto(work, models):
    """Called by the authorized controller, using a dedicated resumable directory."""
    _authorize_auto()
    if not work.is_absolute() or work.is_symlink() or work.resolve().is_relative_to(ROOT):
        raise PermissionError("Use a private external smoke directory")
    return _run(work, models, resume=True)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _problems(row, setting, index, devices):
    """No correctness or short-cap parse gate. Calibration uses longer outputs."""
    if (
        row.get("name") != setting.name
        or row.get("replica") != index
        or row.get("uuid") != devices
        or len(devices) != setting.tp
    ):
        yield "replica or GPU identity"
    if (
        row.get("cap") != CAP
        or row.get("n") != len(FORMATS)
        or row.get("verified_inputs") != len(FORMATS)
        or row.get("missing") != 0
    ):
        yield "incomplete verified batch"
    channels = row.get("channels")
    # The 128-token smoke cap intentionally permits a counted open thought.
    allowed = {"empty", "counted", "truncated_open"} if setting.on else {"off"}
    if (
        not isinstance(channels, dict)
        or not set(channels) <= allowed
        or not all(type(n) is int and n >= 0 for n in channels.values())
        or sum(channels.values()) != len(FORMATS)
        or (setting.on and row.get("missing_thought_count") != 0)
    ):
        yield "unexpected or missing channel"
    if setting.key in VISION and (
        row.get("language_model_only_requested") is not True
        or row.get("language_model_only") is not True
    ):
        yield "language_model_only not effective"
    capacity = row.get("total_gib")
    if (
        not isinstance(capacity, list)
        or len(capacity) != setting.tp
        or any(not _positive(x) or not 45000 <= x * 1024 <= 50500 for x in capacity)
        or any(
            not _positive(row.get(k)) or row[k] >= min(capacity)
            for k in ("load_peak_gib", "peak_gb")
        )
    ):
        yield "missing or out-of-range NVML memory"
    if not _positive(row.get("load_seconds")) or not _positive(row.get("batch_wall_seconds")):
        yield "incomplete load/generation timing"


def decision(report):
    """Recheck the entire synthetic grid independently from its saved decision."""
    issues = []
    replicas, uuids = report.get("replicas"), report.get("uuids")
    if not isinstance(replicas, dict):
        return dict(decision="REVIEW", issues=["missing replica reports"])
    if (
        not isinstance(uuids, list)
        or len(uuids) != 4
        or not all(
            isinstance(u, str)
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", u)
            for u in uuids
        )
        or len(set(u.lower() for u in uuids)) != 4
    ):
        issues.append("invalid four-card UUID mapping")
        uuids = []
    hardware, snapshots = report.get("hardware"), report.get("snapshots")
    if not isinstance(hardware, dict) or hardware.get("family") not in ("Ada", "A6000"):
        issues.append("unverified GPU family")
    if not isinstance(snapshots, dict) or set(snapshots) != set(CHECKPOINTS):
        issues.append("incomplete checkpoint set")
    expected = set()
    for name, setting in SETTINGS.items():
        tp = setting.tp
        for index in range(4 // tp):
            key = f"{name}-{index}.json"
            expected.add(key)
            row = replicas.get(key)
            if not isinstance(row, dict):
                issues.append(f"{key} missing")
                continue
            devices = uuids[index * tp : (index + 1) * tp]
            issues.extend(f"{key} {err}" for err in _problems(row, setting, index, devices))
    if set(replicas) - expected:
        issues.append("unexpected replica reports")
    return dict(decision="REVIEW" if issues else "PASS", issues=issues)


def _run(work, models, *, resume):
    check_registry(models)
    if any(
        work.resolve().is_relative_to(Path(model["path"]).resolve())
        for model in models.values()
    ):
        raise PermissionError("Use a work directory outside model snapshots")
    device, uuids = _hardware()
    work.mkdir(mode=0o700, parents=True, exist_ok=resume)
    identity = dict(
        kind="synthetic",
        study=fingerprint(),
        versions=versions(),
        hardware=device,
        snapshots={k: m["sha256"] for k, m in models.items()},
        widths={k: m.get("width") for k, m in models.items()},
    )
    dest = work / "smoke.json"
    if resume and dest.exists():
        return verified_report(work, identity)

    # A preemption can change the physical allocation. Never combine partial
    # evidence across UUID sets, model versions or concurrency limits.
    report = dict(**identity, uuids=uuids, replicas={})
    attempt = work / sha(report) if resume else work
    if attempt.is_symlink():
        raise IntegrityError("Unexpected smoke output link")
    attempt.mkdir(mode=0o700, exist_ok=True)
    for name, setting in SETTINGS.items():
        tp = setting.tp
        per_model = range(4 // tp)
        commands = []
        for i in per_model:
            file = attempt / f"{name}-{i}.json"
            if not file.exists():
                commands.append(
                    (attempt, name, i, uuids[i * tp : (i + 1) * tp], models[setting.key])
                )
            else:
                prior = load(file)
                if file.is_symlink() or prior.pop("receipt_sha256", None) != sha(prior):
                    raise IntegrityError("Changed partial smoke receipt")
        if commands:
            print(f"Synthetic preflight {name}, TP={tp}, replicas={len(commands)}", flush=True)
            _spawn(commands, target=_worker)
        for i in per_model:
            file = f"{name}-{i}.json"
            report["replicas"][file] = load(attempt / file)
    paths = [str((attempt / f).relative_to(work)) for f in report["replicas"]]
    report["files"] = sealed(work, paths, report["study"])
    report.update(decision(report))
    save(dest, report)
    return report


def verified_report(work, identity):
    """Reconcile a resumable summary with the actual 26 per-replica files."""
    report = load(work / "smoke.json")
    if any(report.get(k) != v for k, v in identity.items()):
        raise IntegrityError("Smoke identity mismatch")
    prefix = sha(dict(**identity, uuids=report["uuids"], replicas={}))
    paths = {
        f"{prefix}/{name}-{i}.json" for name, s in SETTINGS.items() for i in range(4 // s.tp)
    }
    verify(work, report["files"], identity["study"])
    if set(report["files"]["files"]) != paths:
        raise IntegrityError("Unexpected smoke file roster")
    for path in paths:
        row = load(work / path)
        if row != report["replicas"][Path(path).name] or row.pop("receipt_sha256", None) != sha(
            row
        ):
            raise IntegrityError("Unrelated smoke summary or replicas")
    if any(report.get(k) != v for k, v in decision(report).items()):
        raise IntegrityError("Inconsistent smoke decision")
    return report
