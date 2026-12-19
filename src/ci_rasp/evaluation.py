"""Delayed test access, deterministic renaming, and complete paired score tables."""

import csv
import re
from math import isclose, isfinite
from io import StringIO
from pathlib import Path

import numpy as np

from .analysis import primary, secondary, vector, depth_summary
from .banks import prepare, load_banks
from .formats import FORMATS
from .matrix import STAGES, jobs as matrix_jobs, parent_key
from .policy import child_seed, study
from .rq2 import costs
from .scoring import score, rules
from .seal import checkpoints
from .study import complete, dispatch, devices, start, upstream
from .storage import atomic, read, write, exclusive, verify, sha, fingerprint


def _setup(args, stage, prior):
    a, folder = start(args, stage)
    src = Path(args.source).resolve()
    receipt = upstream(src, prior)
    if a.get("upstream") != sha(src / "complete.json"):
        raise ValueError("Unapproved upstream run")
    return a, folder, src, receipt


def llm_bank(args):
    _, folder, src, _ = _setup(args, "rq3", "score")
    with exclusive(folder / ".controller"):
        prepare(
            folder / "banks",
            "rq3",
            study()["seeds"]["rq3_seed"],
            set(read(src / "banks/shapes.json")),
        )
        complete(folder, [folder / "banks/manifest.json", folder / "banks/shapes.json"])
        print(folder / "banks")


def variants(views, test_seed):
    from .data import rename, validate

    out = {"main": views}
    seen = {views[0].names}
    for i in range(100):
        alt = rename(views, child_seed(test_seed, 1, i))
        if alt[0].names in seen:
            continue
        validate(alt, "test")
        seen.add(alt[0].names)
        out[f"rename{len(out)}"] = alt
        if len(out) == 3:
            return out
    raise ValueError("Could not draw two distinct relabelings")


def _grid(job):
    if job["phase"] not in ("A", "B"):
        raise ValueError("Only trained A and B decoders may be scored")
    return checkpoints(job)


def decoder_parameters(depth):
    """Decoder only. Check these frozen dimensions against every instantiated model."""
    width, ff = 256, 1024
    tables_and_readout = (38 + 129 + 2) * width + 2 * (width + 1)
    attention = 4 * width * (width + 1)
    feedforward = 2 * width * ff + width + ff
    return tables_and_readout + depth * (attention + feedforward + 4 * width)


def _source(job, step, weights, bank_hash):
    return dict(
        job=job["id"], signature=job["signature"], step=step, weights=weights, bank=bank_hash
    )


def _read_score(path, source):
    marker = path.with_suffix(".digest")
    if not marker.is_file() or not path.is_file() or sha(path) != marker.read_text():
        raise ValueError("Incomplete or corrupted evaluation output")
    payload = read(path)
    if payload.get("source") != source:
        raise ValueError("Evaluation source differs from its task, step, weights or test bank")
    return payload["panels"]


def _evaluate(queue, device, src, folder, test_seed):
    import torch
    from .rq2.batches import Bank
    from .rq2.inference import evaluate
    from .rq2.network import Arm
    from .rq2.persistence import load

    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bank_hash = sha(folder / "banks/manifest.json")
    panels = variants(load_banks(folder / "banks")["test"], test_seed)
    cached = None
    for j in queue:
        root = src / "runs" / j["id"]
        info = read(root / "done.json")
        if info["signature"] != j["signature"]:
            raise ValueError("Checkpoint task signature mismatch")
        verify(root, info["snapshots"])
        fmts = FORMATS if j["fmt"] == "mix" else (j["fmt"],)
        if cached != fmts:
            banks = {k: Bank(v, fmts, device) for k, v in panels.items()}
            cached = fmts
        net = Arm(0, j["depth"], j["pe"]).to(device)
        if sum(p.numel() for p in net.base.parameters()) != decoder_parameters(j["depth"]):
            raise ValueError("Decoder size differs from the frozen architecture")
        end = j["joint_steps"]
        directory = folder / "scores" / j["id"]
        for step in _grid(j):
            rel = f"snapshots/{step:06d}.pt"
            expected = info["snapshots"][rel]
            target = directory / f"{step:06d}.json"
            marker = target.with_suffix(".digest")
            source = _source(j, step, expected, bank_hash)
            if marker.is_file():
                _read_score(target, source)
                continue
            saved = load(root / rel, expected)
            if (
                saved["kind"] != "decoder"
                or saved["step"] != step
                or saved["identity"] != info["stats"]["identity"]
                or any(saved[k] != j[k] for k in ("seed", "depth", "pe", "wd"))
                or tuple(saved["formats"]) != fmts
            ):
                raise ValueError("Incompatible checkpoint")
            net.base.load_state_dict(saved["model"])
            stats = {
                k: evaluate(net, bank, detailed=True)
                for k, bank in banks.items()
                if k == "main" or step == end
            }
            write(target, dict(source=source, panels=stats))
            atomic(marker, sha(target))
        print(device, j["id"], "scored", flush=True)


def _one(row, labels):
    """Recompute every reported success fraction from one intact question panel."""
    if any(not isfinite(row[k]) or row[k] < 0 for k in ("common_rms", "final_rms")):
        raise ValueError("Invalid residual RMS")
    pred = np.asarray(row["pred"])
    hits = np.asarray(row["endpoint_hits"])
    if (
        pred.shape != labels.shape
        or hits.shape != (*labels.shape, 2)
        or not np.isin(pred, [0, 1]).all()
        or not np.isin(hits, [0, 1]).all()
        or row["views"] != len(labels)
    ):
        raise ValueError("Incomplete predictions or endpoint hits")
    correct = pred == labels
    ok = correct.all(-1)
    expected = {
        "J": ok.mean(),
        "acc": correct.mean(),
        "bind": hits.all(-1).mean(),
        "src": hits[..., 0].mean(),
        "dst": hits[..., 1].mean(),
    }
    # Accuracy and the two endpoint marginals use FP32 reductions on the GPU.
    if not np.array_equal(ok, row["tree_j"]) or any(
        not isclose(row[k], v, abs_tol=1e-7, rel_tol=0.0) for k, v in expected.items()
    ):
        raise ValueError("Tree-level and aggregate scores disagree")
    localized = hits.all((1, 2))
    return ok, correct, localized


def _check_schedule(stage, grid):
    """Verify assignment axes as well as the count, independently of evaluation order."""
    if stage not in ("A", "B"):
        raise ValueError("Unexpected evaluation stage")
    remaining = {t["id"]: t for t in matrix_jobs(stage)}
    parents = {parent_key(p): p["id"] for p in matrix_jobs("P")}
    for j in grid:
        expected = remaining.pop(j["id"], None)
        if (
            not expected
            or any(type(j.get(k)) is not type(v) or j[k] != v for k, v in expected.items())
            or j.get("parent_id") != parents[parent_key(expected)]
            or not re.fullmatch(r"[a-f0-9]{64}", j.get("parent_sha256", ""))
            or not re.fullmatch(r"[a-f0-9]{64}", j.get("signature", ""))
        ):
            raise ValueError("Duplicate or invalid seed, model, parent or schedule")
    if remaining:
        raise ValueError("Incomplete evaluation matrix")


def _ordered(tasks):
    tasks = list(tasks)
    if any(j.get("phase") not in ("A", "B") for j in tasks):
        raise ValueError("Unexpected scoring task")
    parents = {}
    for stage in ("A", "B"):
        _check_schedule(stage, [j for j in tasks if j["phase"] == stage])
    for j in tasks:
        if parents.setdefault(j["parent_id"], j["parent_sha256"]) != j["parent_sha256"]:
            raise ValueError("Branches use different parent weights")
    return sorted(
        tasks,
        key=lambda j: (
            j["phase"],
            j["block"],
            j["depth"],
            j["pe"],
            FORMATS.index(j["fmt"]) if j["phase"] == "B" else 0,
        ),
    )


def _observations(folder, job, done, bank_hash, labels, writer):
    """Read all assigned frames and retain only the primary panel for inference."""
    for t in _grid(job):
        key = f"snapshots/{t:06d}.pt"
        source = _source(job, t, done["snapshots"][key], bank_hash)
        panels = _read_score(folder / "scores" / job["id"] / f"{t:06d}.json", source)
        need = {"main", "rename1", "rename2"} if t == job["joint_steps"] else {"main"}
        if set(panels) != need:
            raise ValueError("Incomplete renaming checks")
        formats = FORMATS if job["phase"] == "A" else (job["fmt"],)
        for panel, values in panels.items():
            if set(values) != set(formats):
                raise ValueError("Scored formats differ from the assigned cell")
            for f in formats:
                row = values[f]
                ok, correct, localized = _one(row, labels)
                cj = float(ok[localized].mean()) if localized.any() else None
                writer.writerow(
                    [
                        job["id"],
                        job["phase"],
                        job["block"],
                        job["seed"],
                        job["depth"],
                        job["pe"],
                        t,
                        panel,
                        f,
                        row["J"],
                        row["acc"],
                        row["bind"],
                        cj,
                        int(localized.sum()),
                        row["src"],
                        row["dst"],
                        row["final_rms"],
                        row["common_rms"],
                    ]
                )
                if panel == "main":
                    yield t, f, ok, correct


def _counts(tasks, views):
    snapshots = sum(len(_grid(j)) for j in tasks)
    panels = sum((len(_grid(j)) + 2) * (len(FORMATS) if j["phase"] == "A" else 1) for j in tasks)
    return dict(
        jobs=len(tasks),
        snapshots=snapshots,
        format_panels=panels,
        trees=len(views),
        question_instances=panels * len(views) * 4,
    )


def summarize(folder, tasks, views, *, training, bank_hash):
    cfg = study()
    tasks = _ordered(tasks)
    labels = np.asarray([v.y for v in views])
    heights = np.asarray([max(v.levels) for v in views])
    n = cfg["blocks"]["A"]
    depths = cfg["grid"]["depths"]
    dims = (n, len(depths), len(views))
    a = {p: np.full((*dims, 8), np.nan) for p in ("rope", "nope")}
    correct = {p: np.zeros((*dims, 4, 8), bool) for p in a}
    b = np.full((*dims, 8), np.nan)
    mixed, single = [], []
    starts = {}
    traj = StringIO()
    writer = csv.writer(traj)
    writer.writerow(
        [
            "job",
            "phase",
            "block",
            "seed",
            "depth",
            "pe",
            "step",
            "panel",
            "format",
            "J",
            "acc",
            "bind",
            "conditional_J",
            "conditional_n",
            "src",
            "dst",
            "final_rms",
            "common_rms",
        ]
    )
    for j in tasks:
        block, pe, d = j["block"], j["pe"], depths.index(j["depth"])
        cap = j["joint_steps"]
        done = read(training / "runs" / j["id"] / "done.json")
        parent = read(training / "runs" / j["parent_id"] / "done.json")
        record = costs.training_record(j, done, parent)
        curve = {}
        per_tree = []
        for t, f, ok, acc in _observations(folder, j, done, bank_hash, labels, writer):
            ii = FORMATS.index(f)
            if t == 0 and pe == "rope":
                key = block, d, f
                if j["phase"] == "A":
                    starts[key] = acc
                elif not np.array_equal(starts[key], acc):
                    raise ValueError("Step-zero predictions differ from the shared start")
            if j["phase"] == "A":
                if t == cap:
                    a[pe][block, d, :, ii] = ok
                    correct[pe][block, d, :, :, ii] = acc
            else:
                curve[t] = float(ok.mean())
                per_tree.append(ok.astype(float))
        if j["phase"] == "A":
            mixed.append(dict(record, J=vector(a[pe][block, d].mean(0))))
        else:
            matrix = np.array(per_tree)
            b[block, d, :, FORMATS.index(j["fmt"])] = (
                (matrix[1:] + matrix[:-1]).T @ np.diff(_grid(j))
            ) / (2 * cap)
            single.append(dict(record, **costs.learning_record(curve)))
    if not all(np.isfinite(x).all() for x in [*a.values(), b]):
        raise ValueError("Missing seed, depth or representation")
    config = cfg["analysis"]
    seed = cfg["seeds"]["bootstrap_seed"]
    draws = config["bootstrap_draws"]
    b4 = b[:, depths.index(4)]
    main = primary(
        {"R01": a["nope"].mean(1), "R02": a["rope"].mean(1), "R03": b4},
        heights,
        seed,
        draws,
        config["alpha"],
    )
    main["R03-shared"] = dict(main.pop("R03"), depth=4, metric="joint_auc")
    main["counts"] = _counts(tasks, views)
    main["counts"]["A"] = len(mixed)
    main["counts"]["B"] = len(single)
    main["counts"]["parents"] = len({j["parent_id"] for j in tasks})
    main["decoder_parameters"] = {str(d): decoder_parameters(d) for d in depths}
    main["seeds"] = cfg["seeds"]["formal"]
    main["bootstrap"] = dict(seed=seed, draws=draws)
    extra = secondary(a, correct, heights)
    extra["B_depth"], extra["depth_contrasts"] = depth_summary(a, b, heights, seed, draws)
    extra["B1"] = score(rules(), vector(b4.mean((0, 1))), "v2")[0]
    extra["A_by_job"] = mixed
    extra["B2"] = single
    extra["fixed_warmup"] = costs.report(mixed, single, n)
    out = folder / "summary"
    atomic(out / "curves.csv", traj.getvalue())
    write(out / "primary.json", main)
    write(out / "secondary.json", extra)
    atomic(out / "README.md", _markdown(main, extra))
    return [out / name for name in ("README.md", "primary.json", "secondary.json", "curves.csv")]


def _markdown(main, extra):
    count = main["counts"]
    lines = [
        "# Paired concept inclusion scores",
        "",
        f"All {len(main['seeds'])} seed blocks are included. The {count['jobs']} models share "
        f"{count['trees']} test trees. J requires all four answers on a tree to be correct. "
        f"Scoring covers {count['snapshots']:,} snapshots and {count['question_instances']:,} "
        "question instances, including two final name permutations.",
        "",
        "R01 and R02 average endpoint J equally over four depths within each seed. "
        "R03-shared uses the 4-layer RoPE branches and normalized joint area over 68 frames.",
        "",
        "| Claim | Direction hits | Mean gap | Minimum gap | Seeds with positive gap | Seeds with majority hits |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("R01", "R02", "R03-shared"):
        row = main[name]
        r = row["point"]
        lines.append(
            f"| {name} | {r['hits']}/{r['pairs']} | {r['gap']:.4f} | {r['min_gap']:.4f} "
            f"| {row['wins_gap']}/{row['blocks']} | {row['wins_hits']}/{row['blocks']} |"
        )
    for k in ("A", "B"):
        r = main[k]
        lines.extend(
            [
                "",
                f"Family {k} has intersection p = {r['intersection_p']:.6g}. "
                f"Overall criterion met = {r['overall']}. All simultaneous direction bounds positive = {r['all_directions']}.",
            ]
        )
    lines += [
        "",
        "## Single-format normalized area by depth (descriptive)",
        "",
        "| Depth | Decoder parameters | " + " | ".join(FORMATS) + " |",
        "|---|---:|" + "---:|" * len(FORMATS),
    ]
    for d, v in extra["B_depth"].items():
        size = f"{main['decoder_parameters'][d]:,}" if d in main["decoder_parameters"] else "—"
        label = "Equal mean" if d == "equal_depth" else d
        lines.append(
            f"| {label} | {size} | " + " | ".join(f"{v['formats'][f]:.4f}" for f in FORMATS) + " |"
        )
    lines.extend(costs.markdown(extra["fixed_warmup"]))
    return "\n".join(lines) + "\n"


def _score_files(folder, tasks):
    """Require a unique score and committed digest for each scheduled decoder."""
    root = folder / "scores"
    dirs = {root / j["id"] for j in tasks}
    if root.is_symlink() or set(root.iterdir()) != dirs or any(d.is_symlink() for d in dirs):
        raise ValueError("Incomplete or unexpected score folders")
    files = []
    for j in tasks:
        directory = root / j["id"]
        expected = [directory / f"{t:06d}.{ext}" for t in _grid(j) for ext in ("json", "digest")]
        # A killed atomic writer may leave an uncommitted temporary sibling.
        found = set(directory.glob("*.json")) | set(directory.glob("*.digest"))
        if found != set(expected) or any(p.is_symlink() for p in expected):
            raise ValueError("Incomplete or unexpected independent scoring grid")
        files.extend(expected)
    return files


def run(args, *, verified_digest=None):
    if not verified_digest or sha(Path(args.source) / "complete.json") != verified_digest:
        raise PermissionError("Use ./lab rq2 to verify all formal checkpoints before scoring")
    a, folder, src, up = _setup(args, "score", "confirmation")
    if (
        a["upstream"] != verified_digest
        or up["stages"] != list(STAGES)
        or up["tau"] != costs.WARM
        or up["wd"] != 0.3
        or read(src / "identity.json")["release"] != a["release"]
    ):
        raise ValueError("Score authorization or training receipt changed")
    with exclusive(folder / ".controller"):
        if (folder / "complete.json").exists():
            if upstream(folder, "score")["parent"] != fingerprint(up):
                raise ValueError("Score receipt belongs to another training run")
            print("Scoring already complete")
            return
        tasks = []
        for stage in ("A", "B"):
            grid = read(src / f"{stage}-jobs.json")
            _check_schedule(stage, grid)
            tasks.extend(grid)
        jobs = _ordered(tasks)
        test_seed = study()["seeds"]["test_seed"]
        gpus = devices(args.gpus)
        prior = set(read(src / "shapes.json"))
        data = prepare(folder / "banks", "score", test_seed, prior)
        from .data import validate, shape_key

        views = data["test"]
        validate(views, "test")
        if len(views) != 640 or prior.intersection(shape_key(v.levels) for v in views):
            raise ValueError("Independent test size or exclusions changed")
        bank = folder / "banks/manifest.json"
        bank_hash = sha(bank)
        dispatch(_evaluate, jobs, gpus, src, folder, test_seed)
        paths = _score_files(folder, jobs)
        paths += summarize(folder, jobs, views, training=src, bank_hash=bank_hash)
        if sha(bank) != bank_hash or sha(src / "complete.json") != verified_digest:
            raise ValueError("Training receipt or independent panel changed during scoring")
        complete(
            folder,
            paths + [bank, folder / "banks/shapes.json", folder / "banks/test.jsonl"],
            parent=fingerprint(up),
        )
        print("Scoring complete", folder / "summary", "receipt", sha(folder / "complete.json"))
