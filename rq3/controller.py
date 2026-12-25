"""Execute individual phases and seal receipts for the B1 controller."""

import json
import multiprocessing as mp
import os
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from uuid import UUID

import numpy as np

from ci_rasp.rq3.prompts import canonical

from . import scaling
from .engine import LocalEngine, collect, distribute, execute, sha
from .models import (
    CHECKPOINTS,
    OUTPUT_CAP,
    DUAL,
    EXTERNAL,
    FULL,
    SETTINGS,
    STUDY,
    decision,
    parse_stats,
)
from .workflow import (
    check_registry,
    device_family,
    file_hash,
    fingerprint,
    load,
    local_tokenizer,
    read_rows,
    save,
    sealed,
    verify,
    versions,
)


def phases():
    return [
        ("off", {k + "-off": ("natural", "paired") for k in CHECKPOINTS}),
        ("natural", {k + "-on": ("natural",) for k in DUAL}),
        ("extra", {k + "-on": ("extra",) for k in FULL}),
        ("ncbi", {s.name: ("ncbi",) for s in SETTINGS.values() if s.key in EXTERNAL}),
    ]


def schedule(rows, panels):
    kept = []
    batches = defaultdict(list)
    for r in rows:
        if r["panel"] not in panels:
            continue
        if r["panel"] == "extra":
            batches[r["batch"]].append(r)
        else:
            kept.append(r)
    for i, batch in sorted(batches.items()):
        keys = {(r["block"], r["query"]) for r in batch}
        if (
            len(keys) != 100
            or len(batch) != 200
            or len({r["first"] for r in batch}) != 1
            or {(r["block"], r["query"], r["fmt"]) for r in batch}
            != {(*k, f) for k in keys for f in ("A", "H")}
        ):
            raise ValueError(f"Incomplete timing batch {i}")
        # The original random encounter order defines one permutation for both formats.
        order = {}
        for r in batch:
            order.setdefault((r["block"], r["query"]), len(order))
        kept.extend(sorted(batch, key=lambda x: order[x["block"], x["query"]]))
    if not kept:
        raise ValueError("No requests for scheduled job")
    return kept


def technical(rows):
    """No accuracy or labels are used in calibration."""
    counts = [r["O"] for r in rows if r["O"] is not None]

    def maximum(k):
        return max((r[k] for r in rows if r.get(k) is not None), default=None)

    def mean(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(vals)) if vals else None

    # A replica handles one generation batch at a time. Summing each member's
    # share charges a batch once, including technical retries. Never average
    # per-request latency to estimate service throughput.
    complete = all(r.get("timing_complete", True) for r in rows)
    shares = [r.get("all_attempt_seconds", r.get("amortized_seconds")) for r in rows]
    wall = sum(shares) if complete and shares and None not in shares else None
    panels = defaultdict(list)
    for r in rows:
        if r.get("panel") in {"natural", "paired", "extra", "ncbi"}:
            label = "ncbi/" + r["view"] if r["panel"] == "ncbi" else r["panel"]
            panels[label].append(r)
    return dict(
        **parse_stats(rows),
        panels={k: parse_stats(v) for k, v in panels.items()},
        channels=dict(Counter(r.get("channel") for r in rows)),
        peak_gb=maximum("peak_gb"),
        ttft=mean("ttft"),
        latency_seconds=mean("latency"),
        latency_sources=dict(Counter(r.get("timing_source", "unavailable") for r in rows)),
        batch_wall_seconds=wall,
        seconds_per_completion=wall / len(counts) if counts and wall is not None else None,
        throughput_per_second=len(counts) / wall if wall else None,
        retries=sum(r.get("attempts", 1) - 1 for r in rows),
        max_input=maximum("I"),
    )


def calibrate_all(callback):
    """Collect independent technical diagnoses. Shared integrity errors still stop the run."""
    return {key: calibrate_weight(key, callback) for key in CHECKPOINTS}


def calibrate_weight(key, callback):
    data = {s.name: callback(s.name, OUTPUT_CAP) for s in SETTINGS.values() if s.key == key}
    return dict(
        decision=decision(data, OUTPUT_CAP),
        cap=OUTPUT_CAP,
        rounds={str(OUTPUT_CAP): {name: technical(rows) for name, rows in data.items()}},
    )


def validate_calibration(cal):
    """Both entry points require one complete round at exactly the study budget."""
    if set(cal["weights"]) != set(CHECKPOINTS):
        raise ValueError("Missing checkpoint decision")
    for key, result in cal["weights"].items():
        names = {s.name for s in SETTINGS.values() if s.key == key}
        if (
            result["cap"] != OUTPUT_CAP
            or set(result["rounds"]) != {str(OUTPUT_CAP)}
            or set(result["rounds"][str(OUTPUT_CAP)]) != names
            or result["decision"] not in {"PASS", "REVIEW"}
        ):
            raise ValueError("Wrong calibration budget or setting roster")
    passed = all(v["decision"] == "PASS" for v in cal["weights"].values())
    if cal["decision"] != ("PASS" if passed else "REVIEW"):
        raise ValueError("Inconsistent calibration gate")
    return passed


class PeakMemory:
    """Sample max used memory on any physical card assigned to this replica."""

    def __init__(self, devices):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.cards = [nv.nvmlDeviceGetHandleByUUID(d) for d in devices]
        self.event = threading.Event()
        self.reset()
        threading.Thread(target=self._track, daemon=True).start()

    def reset(self):
        self.peak = 0.0
        self._sample()

    def _sample(self):
        self.peak = max(
            self.peak, max(self.nv.nvmlDeviceGetMemoryInfo(c).used for c in self.cards) / 2**30
        )

    def _track(self):
        while not self.event.wait(0.1):
            self._sample()


def configure_worker(index, tp):
    # Keep launcher selectors for CUDA. NVML separately receives the UUIDs
    # resolved from the parent's already remapped CUDA ordinals.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    indices = range(index * tp, (index + 1) * tp)
    selectors = (
        [str(i) for i in indices]
        if mask is None
        else mask.split(",")[indices.start : indices.stop]
    )
    if len(selectors) != tp:
        raise ValueError("Incomplete CUDA allocation")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selectors)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _worker(work, task, devices, assignments, index, limits, model, cap, context, template):
    name, split, panels = task
    configure_worker(index, SETTINGS[name].tp)
    from .smoke import _visible_uuids

    s = SETTINGS[name]
    parts = distribute(schedule(read_rows(work / f"{split}-{name}.jsonl"), panels), s.shards)
    active, allocated = limits

    def pause():
        return scaling.target(work.parent, allocated) != active

    if pause():
        raise SystemExit(scaling.HANDOVER)
    tok = local_tokenizer(model["path"])
    if sha(tok.get_chat_template()) != template:
        raise ValueError("Changed chat template")
    tracker = PeakMemory(devices)
    engine = LocalEngine(
        s, tok, model["path"], cap, model.get("engine_width", model["width"]), context
    )
    engine.monitor = tracker
    try:
        # Match smoke: let vLLM initialize CUDA before querying properties.
        if _visible_uuids() != devices:
            raise ValueError("Worker GPU order differs from preflight")
        for logical, file in assignments:
            if execute(parts[logical], file, engine, width=model["width"], pause=pause) is False:
                raise SystemExit(scaling.HANDOVER)
    finally:
        tracker.event.set()


def _hardware():
    import torch

    d = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    family = device_family([(x.name, x.total_memory // 2**20) for x in d])
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        raw = [entry.strip() for entry in mask.split(",")]
        if "" in raw or len(raw) != len(d) or len(set(raw)) != len(d):
            raise ValueError("CUDA visibility does not match the allocated device count")
    uuids = ["GPU-" + str(UUID(str(getattr(x, "uuid", "")).removeprefix("GPU-"))) for x in d]
    if len(set(uuids)) != len(d):
        raise ValueError("CUDA cards must have distinct NVML UUIDs")
    return dict(family=family, cuda=torch.version.cuda), uuids


class WorkerFailure(RuntimeError):
    def __init__(self, command, exit_code):
        if isinstance(command[1], tuple):
            setting, _, _ = command[1]
            replica = command[4]
        else:
            setting, replica = command[1:3]
        name = setting.upper().replace("-", "_") if setting in SETTINGS else "UNKNOWN"
        reason = f"SIGNAL_{-exit_code}" if exit_code < 0 else f"EXIT_{exit_code}"
        self.code = f"WORKER_{name}_{replica}_{reason}"
        super().__init__(self.code)


def _spawn(commands, target=_worker):
    processes = []
    paused = False
    try:
        for command in commands:
            p = mp.get_context("spawn").Process(target=target, args=command)
            p.start()
            processes.append(p)
        # Stop peer replicas as soon as a worker exits abnormally.
        from multiprocessing.connection import wait

        pending = {
            p.sentinel: (p, command) for p, command in zip(processes, commands, strict=True)
        }
        while pending:
            for ready in wait(pending):
                p, command = pending.pop(ready)
                p.join()
                if p.exitcode == scaling.HANDOVER and target is _worker:
                    paused = True  # Peers finish their current batch or whole A/H pair.
                elif p.exitcode:
                    raise WorkerFailure(command, p.exitcode)
        return paused
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join()


def _inputs(work):
    meta = load(work / "input.json")
    verify(work, meta["inputs"], fingerprint())
    return meta


def run(work, *, calibration, expected_uuids=None):
    import fcntl

    with (work / ".controller").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(work, calibration, expected_uuids)


def _run(work, calibration, expected_uuids=None):
    meta = _inputs(work)
    check_registry(meta["models"])
    if versions() != meta["versions"]:
        raise ValueError("Runtime versions changed")
    device, ids = _hardware()
    if expected_uuids is not None and ids != expected_uuids:
        raise ValueError("Allocation changed after the synthetic check")
    split = "calibration" if calibration else "test"
    phase = "calibration" if calibration else "evaluation"
    dest = work / (phase + ".json")
    if dest.exists():
        raise FileExistsError("Phase already closed")
    source = file_hash(work / "input.json")
    if not calibration:
        cal = load(work / "calibration.json")
        verify(work, cal["receipts"], source)
        if not validate_calibration(cal) or cal["hardware"] != device:
            raise ValueError("All checkpoints must pass on the same hardware")
        source = sha([source, file_hash(work / "calibration.json")])
    stamp = work / f"{phase}-identity.json"
    identity = dict(inputs=source, hardware=device)
    if not stamp.exists():
        save(stamp, identity)
    if load(stamp) != identity:
        raise ValueError("Mismatched restart")
    logs = []

    def job(label, name, panels, cap):
        s = SETTINGS[name]
        n = s.shards
        files = [f"{phase}-{label}-{name}-{cap}-{i}.jsonl" for i in range(n)]
        # Calibrate with the same available context as all subsequent prompts.
        context = (
            max(
                info["max_length"]
                for f, info in meta["sizes"].items()
                if f.split("-", 1)[1].startswith(s.key + "-")
            )
            + cap
        )
        model = meta["models"][s.key]
        task = (name, split, panels)
        rows = schedule(read_rows(work / f"{split}-{name}.jsonl"), panels)
        parts = distribute(rows, n)
        while True:
            # Each file always owns the same rows. Reassign only incomplete
            # files, after every writer from the previous layout has exited.
            pending = []
            for i, part in enumerate(parts):
                file = work / files[i]
                if file.is_file() and not file.with_suffix(".pending").exists():
                    try:
                        collect(part, [file])
                    except ValueError:
                        pass  # execute validates the partial log under its writer lock.
                    else:
                        continue
                pending.append((i, file))
            if not pending:
                break
            cards = scaling.active(work.parent, len(ids))
            slots = scaling.layout(cards, s.tp)
            groups = defaultdict(list)
            for i, file in pending:
                groups[slots[i]].append((i, file))
            commands = [
                (
                    work,
                    task,
                    ids[slot * s.tp : (slot + 1) * s.tp],
                    shards,
                    slot,
                    (cards, len(ids)),
                    model,
                    cap,
                    context,
                    meta["templates"][s.key],
                )
                for slot, shards in groups.items()
            ]
            print(
                f"{phase} {label} {name} cap={cap} TP={s.tp} GPUs={cards}/{len(ids)} "
                f"replicas={len(commands)} pending_shards={len(pending)}/{n}",
                flush=True,
            )
            if not _spawn(commands):
                break
        logs.extend(files)
        if Counter(r["panel"] for r in rows) != {
            p: s.counts(calibration, trees=meta["ncbi_trees"])[p] for p in panels
        }:
            raise ValueError("Incomplete job")
        completed = collect(rows, [work / f for f in files])
        for row in completed:
            if not row["missing"] and (
                not 0 <= row["O"] <= cap or (row["truncated"] and row["O"] != cap)
            ):
                raise ValueError("Unexpected generation limit or context clipping")
        return completed

    start = time.monotonic()
    result = {}
    if calibration:
        result = calibrate_all(
            lambda name, cap: job("all", name, tuple(SETTINGS[name].counts(True)), cap)
        )
    else:
        for label, items in phases():
            for name, panels in items.items():
                cap = cal["weights"][SETTINGS[name].key]["cap"]
                result[label + "/" + name] = technical(job(label, name, panels, cap))
    save(
        dest,
        dict(
            hardware=device,
            weights=result,
            decision=(
                ("PASS" if all(v["decision"] == "PASS" for v in result.values()) else "REVIEW")
                if calibration
                else "COMPLETE"
            ),
            receipts=sealed(work, logs, source),
            latest_invocation_seconds=time.monotonic() - start,
        ),
    )


def _json(value):
    return json.loads(json.dumps(value, allow_nan=False, default=lambda x: x.item()))


def _publish(path, content):
    """Atomically create one artifact. Only byte-identical interrupted work may be reused."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "staged"
        with staged.open("wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != content:
                raise ValueError(f"Conflicting report artifact {path.name}") from None


def make_report(work, rows, *, draws, appendix=True):
    from .analysis import summarize
    from . import budget
    from .architecture import architecture

    native = [r for r in rows if r["panel"] != "ncbi"]
    external = [r for r in rows if r["panel"] == "ncbi"]
    result = summarize(native, seed=STUDY["seed"], draws=draws)
    result["budget"] = budget.summarize(rows, seed=STUDY["seed"], draws=draws)
    if external:
        from . import external_stats

        result["ncbi"] = external_stats.summarize(external, seed=STUDY["seed"], draws=draws)
    if appendix:
        result["architecture"] = architecture(native, seed=STUDY["seed"], draws=draws)

    def number(x):
        return "—" if x is None else f"{x:.4f}"

    lines = [
        "# RQ3 · Paired evaluation",
        "",
        f"Maximum {OUTPUT_CAP:,} output tokens per question, with natural stopping. "
        "Truncated answers count as errors and consume their actual token cost. "
        "The main H2-N contrast measures spending within this budget.",
        "",
        "| Test | Gemma 26B | Granite 8B | Qwen3.6 35B | All three |",
        "|---|---|---|---|---|",
    ]

    def flag(v):
        return "Unresolved" if v is None else ("Supported" if v else "Not supported")

    for k, v in result["replication"].items():
        lines.append(
            "| "
            + " | ".join(
                [k, *[flag(v[f]) for f in ("gemma26", "granite8", "qwen36", "all_three")]]
            )
            + " |"
        )
    sparse = [
        name
        for name, z in result["settings"].items()
        if z.get("H1", {}).get("sparse_review_required")
    ]
    if sparse:
        lines += [
            "",
            "**Sparse disagreements require review.** Fewer than ten trees "
            "contribute a disagreement for " + ", ".join(sparse) + ". No automatic "
            "confirmation for these settings.",
        ]
    lines.extend(
        [
            "",
            "## H1 · Four correct answers on the same tree",
            "",
            "| Checkpoint | ΔJ | Lower | Positive / 20 | Discordant trees | Mixture e | Decision |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for s, z in result["settings"].items():
        if "H1" not in z:
            continue
        d = z["H1"]
        p = d.get("P", {})
        e = d.get("mixture_e")
        lines.append(
            "| "
            + " | ".join(
                [
                    s,
                    number(p.get("estimate")),
                    number(p.get("lower")),
                    str(d.get("hits", "—")),
                    str(d.get("discordant_trees", "—")),
                    "—" if e is None else f"{e:.4g}",
                    d.get("status", "UNRESOLVED"),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Mean ΔJ by predeclared group. Counts in brackets give strictly positive directions.",
        "",
        "| Setting | Named (12) | Level (6) | Local (2) | Without named (8) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, z in result["settings"].items():
        if "H1" not in z:
            continue
        cells = []
        for k in ("B12", "B6", "B2", "without_named"):
            group = z["H1"].get(k, {})
            cells.append(number(group.get("estimate")) + " [" + str(group.get("hits", "—")) + "]")
        lines.append("| " + " | ".join([name, *cells]) + " |")

    def lower(d, field):
        v = d.get(field, {}) or {}
        return (
            number(v.get("estimate"))
            + " ("
            + number(v.get("decision_lower", v.get("lower")))
            + ")"
        )

    lines.extend(
        [
            "",
            "## H2-N · Change in G(T) with tree height",
            "",
            "One-sided 98.75% lower bounds are in parentheses.",
            "",
            "| Setting | High − low | XML interaction | Without A |",
            "|---|---:|---:|---:|",
        ]
    )
    for s, z in result["settings"].items():
        if "H2-N" in z:
            d = z["H2-N"]["natural"].get("high_minus_low", {})
            lines.append(
                "| "
                + " | ".join([s, *[lower(d, k) for k in ("G_T", "xml", "G_T_without_A")]])
                + " |"
            )
    lines += [
        "",
        "G(T) by height and mean savings over the 20 directions, in tokens.",
        "",
        "| Setting | h4 | h5 | h6 | h7 | h8 | Saved T | Saved O | Saved U |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, z in result["settings"].items():
        if "H2-N" not in z:
            continue
        d = z["H2-N"]["natural"]
        cells = [number(d["curve"].get(h, {}).get("G_T", {}).get("estimate")) for h in range(4, 9)]
        cells.extend(number(d["savings"].get(k, {}).get("estimate")) for k in ("T", "O", "U"))
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend(
        [
            "",
            "## H4 · A to H at matched quality",
            "",
            "| Setting | Trees | J_H (lower) | H − A (lower) | U ratio (upper) | Clean timing pairs |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for s, z in result["settings"].items():
        if "H4" in z:
            q = z["H4"]
            ratio = q.get("U_H_over_A") or {}
            u = number(ratio.get("estimate")) + " (" + number(ratio.get("upper")) + ")"
            lines.append(
                "| "
                + " | ".join(
                    [
                        s,
                        str(q["n"]),
                        lower(q, "J_H"),
                        lower(q, "H_minus_A"),
                        u,
                        str(q["device"]["clean_pairs"]),
                    ]
                )
                + " |"
            )
    lines.extend(budget.markdown(result["budget"]))
    lines += [
        "",
        "### Secondary sensitivity checks",
        "",
        "The H2-N column extends open cuts in the adverse direction. For H4 we credit "
        "all A cuts as correct and charge extra output only to H cuts. These scenarios "
        "do not change the primary decisions. Bounds are one-sided at 98.75%.",
        "",
        "| Setting | Extra allowance | H2-N worst lower | H minus optimistic A lower | Worst U ratio upper |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, z in result["settings"].items():
        if "H4" not in z:
            continue
        tail = z["H2-N"]["natural"].get("tail", {}).get("by_K", {})
        pro = z["H4"].get("pro_A", {})
        for k, case in pro.get("by_K", {}).items():
            ratio = case["U_H_over_A"]
            cells = [
                name,
                str(k),
                number(tail.get(k, {}).get("min", {}).get("lower")),
                number(pro["H_minus_A_plus"]["decision_lower"]),
                number(ratio.get("max", ratio).get("upper")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Where the A to H saving comes from",
        "",
        "Each cell contributes to the full-sample mean of U(A) minus U(H). "
        "The last two columns give fractions of all question pairs.",
        "",
        "| Setting | Neither cut | Only A cut | Only H cut | Both cut | A cut, H correct | H cut, A correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, z in result["settings"].items():
        part = z.get("H4", {}).get("decomposition", {}).get("question")
        if not part:
            continue
        cells = [
            number(part["groups"][g]["contribution"]["estimate"])
            for g in ("neither", "A_only", "H_only", "both")
        ]
        cells.extend(number(part[k]["estimate"]) for k in ("A_cap_H_correct", "H_cap_A_correct"))
        lines.append("| " + " | ".join([name, *cells]) + " |")
    if external:
        ext = result["ncbi"]
        lines += [
            "",
            "## NCBI Taxonomy · Paired transfer",
            "",
            f'{ext["n"]} trees. Intervals in results.json also cluster by parent TaxID.',
            "",
            "| Setting | Anonymous ΔJ | Scientific ΔJ | Difference | Permuted ΔJ |",
            "|---|---:|---:|---:|---:|",
        ]
        for setting, views in ext["settings"].items():
            cells = [
                number(views.get(k, {}).get("P", {}).get("estimate"))
                for k in ("anonymous", "scientific", "scientific_minus_anonymous", "permuted")
            ]
            lines.append("| " + " | ".join([setting, *cells]) + " |")
        lines += [
            "",
            "Scientific names. Cost differences compare named with generic closing tags. "
            "Positive values mean that repeating the name costs more tokens.",
            "",
            "| Setting | Contrast | ΔI | ΔT | ΔO | ΔU |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for setting, views in ext["settings"].items():
            for pair in ("N-A", "NH-H"):
                costs = views["scientific"]["tradeoffs"][pair]
                cells = [number(costs.get(k, {}).get("estimate")) for k in ("I", "T", "O", "U")]
                lines.append("| " + " | ".join([setting, pair, *cells]) + " |")
        lines += [
            "",
            "Tree-free knowledge and spelling controls.",
            "",
            "| View | Rule or checkpoint | Accuracy | J |",
            "|---|---|---:|---:|",
        ]
        for key, views in ext["settings"].items():
            if "prior" in views:
                d = views["prior"]
                lines.append(
                    f'| Prior | {key} | {number(d["accuracy"]["estimate"])} | {number(d["J"]["estimate"])} |'
                )
        for key, rules in ext["lexical"].items():
            for rule, d in rules.items():
                lines.append(
                    f'| {key} | {rule} | {number(d["accuracy"]["estimate"])} | {number(d["J"]["estimate"])} |'
                )
    lines += [
        "",
        "Full estimates, missingness, group support and intervals are in results.json.",
    ]
    _publish(work / "results.json", (canonical(_json(result)) + "\n").encode())
    _publish(work / "summary.md", ("\n".join(lines) + "\n").encode())


def report(work):
    inputs = _inputs(work)
    cal = load(work / "calibration.json")
    verify(work, cal["receipts"], file_hash(work / "input.json"))
    if not validate_calibration(cal):
        raise ValueError("Technical review incomplete")
    meta = load(work / "evaluation.json")
    verify(
        work,
        meta["receipts"],
        sha([file_hash(work / "input.json"), file_hash(work / "calibration.json")]),
    )
    rows = []
    for name, s in SETTINGS.items():
        prompts = list(read_rows(work / f"test-{name}.jsonl"))
        if Counter(r["panel"] for r in prompts) != s.counts(False, trees=inputs["ncbi_trees"]):
            raise ValueError("Wrong request roster")
        files = [work / f for f in meta["receipts"]["files"] if f"-{name}-" in f]
        scored = collect(prompts, files)
        cap = cal["weights"][s.key]["cap"]
        for row in scored:
            row["cap"] = cap
        rows.extend(scored)
    from .workflow import validate_matrix

    validate_matrix(rows, False, inputs["ncbi_trees"])
    make_report(work, rows, draws=STUDY["draws"])
    manifest = sealed(work, ["results.json", "summary.md"], file_hash(work / "evaluation.json"))
    _publish(work / "report.json", (canonical(manifest) + "\n").encode())
