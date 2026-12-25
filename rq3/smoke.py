"""Synthetic parser and full-context checks. No study panels or scores."""

import math
import re
import time
from pathlib import Path
from uuid import UUID

from ci_rasp.formats import FORMATS
from .controller import PeakMemory, _hardware, _spawn, configure_worker, technical
from .engine import IntegrityError, LocalEngine, RetryRequest, _missing, output, sha
from .models import CHECKPOINTS, OUTPUT_CAP, ROOT, SETTINGS, STUDY, check_mode, messages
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
# Largest previously audited prompt. Production sizes come from the new input manifest.
INPUT_RESERVE = 2139
CAPACITY_DECODE = 8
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
            setting=pipe.setting.name,
            amortized_seconds=pipe.generate_seconds / len(rows),
            peak_gb=pipe.peak_gb,
        )
        records.append(r)
    result = technical(records)
    result.update(
        verified_inputs=sum(not r["missing"] for r in records),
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


def _capacity_probe(pipe):
    """Exercise one long prefill and the final decode positions, outside study timing."""
    n = pipe.context - CAPACITY_DECODE
    pattern = pipe.tokenizer(" A B C D", add_special_tokens=False)["input_ids"]
    if not pattern:
        raise IntegrityError("Empty synthetic token pattern")
    ids = (list(pattern) * (1 + n // len(pattern)))[:n]
    params = pipe.cls(
        n=1,
        temperature=0.0,
        max_tokens=CAPACITY_DECODE,
        ignore_eos=True,
        detokenize=False,
    )
    pipe.monitor.reset()
    start = time.monotonic()
    replies = pipe.llm.generate(
        [{"prompt_token_ids": ids.copy()}], sampling_params=[params], use_tqdm=False
    )
    elapsed = time.monotonic() - start
    pipe.monitor._sample()
    if (
        len(replies) != 1
        or list(replies[0].prompt_token_ids or []) != ids
        or len(replies[0].outputs) != 1
        or replies[0].outputs[0].finish_reason != "length"
        or len(replies[0].outputs[0].token_ids) != CAPACITY_DECODE
    ):
        raise IntegrityError("Synthetic request did not reach the context boundary")
    return dict(
        capacity_input=n,
        capacity_output=CAPACITY_DECODE,
        capacity_seconds=elapsed,
        capacity_peak_gib=pipe.monitor.peak,
    )


def _memory_error(exc):
    """Only explicit GPU or KV exhaustion can trigger the next engine width."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        detail = str(exc).lower()
        if type(exc).__name__ == "OutOfMemoryError" or any(
            token in detail
            for token in (
                "cuda out of memory",
                "cuda error: out of memory",
                "no available memory for the cache blocks",
                "larger than the available kv cache memory",
                "larger than the maximum number of tokens that can be stored in kv cache",
            )
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _worker(work, name, index, devices, model):
    setting = SETTINGS[name]
    configure_worker(index, setting.tp)
    tokenizer = local_tokenizer(model["path"])
    rows = fixture(setting, tokenizer, index)
    tracker = PeakMemory(devices)
    try:
        context = max(INPUT_RESERVE, max(r["L"] for r in rows)) + OUTPUT_CAP
        start = time.monotonic()
        try:
            pipe = LocalEngine(setting, tokenizer, model["path"], CAP, model["width"], context)
            pipe.monitor = tracker
            load_seconds = time.monotonic() - start
            tracker._sample()
            load_peak = tracker.peak
            result = _capacity_probe(pipe)
            result.update(probe(rows, pipe))
        except (ValueError, RuntimeError) as exc:
            if model["width"] == 1 or isinstance(exc, IntegrityError) or not _memory_error(exc):
                raise
            failure = dict(name=name, replica=index, uuid=devices, failed_width=model["width"])
            save(work / f"{name}-{index}.json", dict(failure, receipt_sha256=sha(failure)))
            return
        result.update(
            name=name,
            replica=index,
            uuid=_visible_uuids(),
            cap=CAP,
            output_cap=OUTPUT_CAP,
            engine_width=model["width"],
            context=context,
            template_sha256=sha(tokenizer.get_chat_template()),
            load_seconds=load_seconds,
            load_peak_gib=load_peak,
            total_gib=[tracker.nv.nvmlDeviceGetMemoryInfo(c).total / 2**30 for c in tracker.cards],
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


def run_auto(work, models, *, fixed_widths=None):
    """Probe this allocation, preserving selected widths on subsequent allocations."""
    _authorize_auto()
    if not work.is_absolute() or work.is_symlink() or work.resolve().is_relative_to(ROOT):
        raise PermissionError("Use a private external smoke directory")
    return _run(work, models, resume=True, fixed_widths=fixed_widths)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _widths(width):
    while type(width) is int and width > 0:
        yield width
        width //= 2


def _problems(row, setting, index, devices, width):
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
    if (
        type(row.get("engine_width")) is not int
        or row["engine_width"] != width
        or row.get("output_cap") != OUTPUT_CAP
        or type(row.get("max_input")) is not int
        or row["max_input"] <= 0
        or row.get("context") != max(INPUT_RESERVE, row["max_input"]) + OUTPUT_CAP
        or row.get("capacity_input") != row["context"] - CAPACITY_DECODE
        or row.get("capacity_output") != CAPACITY_DECODE
        or not _positive(row.get("capacity_seconds"))
    ):
        yield "unverified engine width or full-context capacity"
    channels = row.get("channels")
    # The 128-token smoke cap intentionally permits a counted open thought.
    allowed = {"empty", "counted", "truncated_open", "repetition_open"} if setting.on else {"off"}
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
            for k in ("load_peak_gib", "capacity_peak_gib", "peak_gb")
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
        or len(uuids) not in (2, 3, 4)
        or not all(
            isinstance(u, str)
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", u)
            for u in uuids
        )
        or len(set(u.lower() for u in uuids)) != len(uuids)
    ):
        issues.append("invalid GPU UUID mapping")
        uuids = []
    hardware, snapshots = report.get("hardware"), report.get("snapshots")
    if not isinstance(hardware, dict) or hardware.get("family") not in ("Ada", "A6000"):
        issues.append("unverified GPU family")
    if not isinstance(snapshots, dict) or set(snapshots) != set(CHECKPOINTS):
        issues.append("incomplete checkpoint set")
    widths, effective = report.get("widths"), report.get("effective_widths")
    if any(
        not isinstance(w, dict) or set(w) != set(CHECKPOINTS) for w in (widths, effective)
    ) or any(
        type(effective[k]) is not int or effective[k] not in _widths(widths[k])
        for k in CHECKPOINTS
    ):
        issues.append("invalid engine concurrency")
        effective = {}
    expected = set()
    for name, setting in SETTINGS.items():
        tp = setting.tp
        for index in range(len(uuids) // tp):
            key = f"{name}-{index}.json"
            expected.add(key)
            row = replicas.get(key)
            if not isinstance(row, dict):
                issues.append(f"{key} missing")
                continue
            devices = uuids[index * tp : (index + 1) * tp]
            errors = _problems(row, setting, index, devices, effective.get(setting.key))
            issues.extend(f"{key} {err}" for err in errors)
    if set(replicas) - expected:
        issues.append("unexpected replica reports")
    return dict(decision="REVIEW" if issues else "PASS", issues=issues)


def _trial_dir(attempt, initial, width):
    return attempt if width == initial else attempt / f"width-{width}"


def _trial(folder, setting, uuids, model):
    """Resume one exact-width trial. A memory failure discards the whole trial."""
    name, tp = setting.name, setting.tp

    def read(file, i):
        if file.is_symlink():
            raise IntegrityError("Unexpected smoke receipt link")
        row = load(file)
        signature = row.pop("receipt_sha256", None)
        if signature != sha(row):
            raise IntegrityError("Changed partial smoke receipt")
        if "failed_width" in row and row != dict(
            name=name, replica=i, uuid=uuids[i * tp : (i + 1) * tp], failed_width=model["width"]
        ):
            raise IntegrityError("Unrelated smoke failure")
        if "failed_width" not in row and row.get("engine_width") != model["width"]:
            raise IntegrityError("Unexpected partial smoke concurrency")
        return dict(row, receipt_sha256=signature)

    commands, rows = [], {}
    for i in range(len(uuids) // tp):
        file = folder / f"{name}-{i}.json"
        if file.exists() or file.is_symlink():
            rows[file.name] = read(file, i)
        else:
            commands.append((folder, name, i, uuids[i * tp : (i + 1) * tp], model))
    if commands:
        print(
            f"Synthetic preflight {name}, TP={tp}, replicas={len(commands)}, "
            f"max_num_seqs={model['width']}",
            flush=True,
        )
        _spawn(commands, target=_worker)
        for _, _, i, _, _ in commands:
            file = folder / f"{name}-{i}.json"
            rows[file.name] = read(file, i)
    return None if any("failed_width" in row for row in rows.values()) else rows


def _run(work, models, *, resume, fixed_widths=None):
    check_registry(models)
    if fixed_widths is not None and (
        not isinstance(fixed_widths, dict)
        or set(fixed_widths) != set(models)
        or any(
            type(width) is not int or width not in _widths(models[key]["width"])
            for key, width in fixed_widths.items()
        )
    ):
        raise IntegrityError("Invalid fixed engine concurrency")
    if any(
        work.resolve().is_relative_to(Path(model["path"]).resolve()) for model in models.values()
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
        widths={k: m["width"] for k, m in models.items()},
    )
    dest = work / "smoke.json"
    if resume and dest.exists():
        report = verified_report(work, identity)
        if report["uuids"] != uuids or (
            fixed_widths is not None and report["effective_widths"] != fixed_widths
        ):
            raise IntegrityError("Smoke report belongs to a different allocation or width")
        return report

    # A preemption can change the physical allocation. Never combine partial
    # evidence across UUID sets, model versions or concurrency limits.
    report = dict(**identity, uuids=uuids, replicas={})
    attempt = work / sha(report) if resume else work
    if attempt.is_symlink():
        raise IntegrityError("Unexpected smoke output link")
    attempt.mkdir(mode=0o700, exist_ok=True)
    report["effective_widths"] = {}
    paths = []
    for key in CHECKPOINTS:
        model = models[key]
        modes = [s for s in SETTINGS.values() if s.key == key]
        widths = (fixed_widths[key],) if fixed_widths is not None else _widths(model["width"])
        for width in widths:
            folder = _trial_dir(attempt, model["width"], width)
            if folder.is_symlink():
                raise IntegrityError("Unexpected smoke output link")
            folder.mkdir(mode=0o700, exist_ok=True)
            accepted = {}
            for setting in modes:
                rows = _trial(folder, setting, uuids, dict(model, width=width))
                if rows is None:
                    break  # Recheck every replica and both modes at the next width.
                accepted.update(rows)
            else:
                report["effective_widths"][key] = width
                report["replicas"].update(accepted)
                paths.extend(str((folder / f).relative_to(work)) for f in accepted)
                break
        else:
            if fixed_widths is not None:
                raise RuntimeError(f"{key}: insufficient capacity at fixed engine width")
            raise RuntimeError(f"{key}: insufficient single-sequence capacity")
    report["files"] = sealed(work, paths, report["study"])
    report.update(decision(report))
    save(dest, report)
    return report


def verified_report(work, identity):
    """Reconcile a resumable summary with this allocation's physical replicas."""
    report = load(work / "smoke.json")
    if any(report.get(k) != v for k, v in identity.items()):
        raise IntegrityError("Smoke identity mismatch")
    prefix = Path(sha(dict(**identity, uuids=report["uuids"], replicas={})))
    paths = set()
    for name, setting in SETTINGS.items():
        width = report["effective_widths"][setting.key]
        initial = identity["widths"][setting.key]
        if type(width) is not int or width not in _widths(initial):
            raise IntegrityError("Invalid smoke concurrency")
        folder = _trial_dir(prefix, initial, width)
        paths.update(
            str(folder / f"{name}-{i}.json") for i in range(len(report["uuids"]) // setting.tp)
        )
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
