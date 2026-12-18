"""Delayed test access, deterministic renaming, and complete paired score tables."""

import csv
from io import StringIO
from pathlib import Path

import numpy as np

from .analysis import primary, secondary, vector
from .banks import prepare, load_banks
from .formats import FORMATS
from .matrix import specs
from .policy import child_seed, study
from .rq2 import costs
from .scoring import frames, learning, score, rules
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
    if job["phase"] in ("B", "C"):
        return frames(job["joint_steps"])
    if job["phase"] != "A":
        raise ValueError("Only trained A, B and optional C decoders may be scored")
    return range(0, job["joint_steps"] + 1, 16000)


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
        end = j["joint_steps"]
        directory = folder / "scores" / j["id"]
        for step in _grid(j):
            rel = f"snapshots/{step:06d}.pt"
            expected = info["snapshots"][rel]
            target = directory / f"{step:06d}.json"
            marker = target.with_suffix(".digest")
            if marker.is_file() and target.is_file():
                if sha(target) != marker.read_text() or read(target)["weights"] != expected:
                    raise ValueError("Stale or corrupted evaluation output")
                continue
            saved = load(root / rel, expected)
            if (
                saved["kind"] != "decoder"
                or saved["step"] != step
                or saved["identity"] != info["stats"]["identity"]
                or tuple(saved["formats"]) != fmts
            ):
                raise ValueError("Incompatible checkpoint")
            net.base.load_state_dict(saved["model"])
            stats = {
                k: evaluate(net, bank, detailed=True)
                for k, bank in banks.items()
                if k == "main" or step == end
            }
            write(target, dict(weights=expected, panels=stats))
            atomic(marker, sha(target))
        print(device, j["id"], "scored", flush=True)


def _one(row, labels):
    pred = np.asarray(row["pred"])
    if pred.shape != labels.shape or not np.isin(pred, [0, 1]).all():
        raise ValueError("Incomplete predictions")
    correct = pred == labels
    ok = correct.all(-1)
    if not np.array_equal(ok, row["tree_j"]) or abs(ok.mean() - row["J"]) > 1e-10:
        raise ValueError("Tree-level and aggregate scores disagree")
    return ok, correct


def summarize(folder, tasks, views, *, training=None):
    cfg = study()
    labels = np.asarray([v.y for v in views])
    heights = np.asarray([max(v.levels) for v in views])
    n = cfg["blocks"]["A"]
    depths = cfg["grid"]["depths"]
    if cfg["blocks"]["B"] != n or depths != [2, 3, 4, 6]:
        raise ValueError("Unpaired study configuration")
    dims = (n, len(depths), len(views))
    a = {p: np.full((*dims, 8), np.nan) for p in ("rope", "nope")}
    correct = {p: np.zeros((*dims, 4, 8), bool) for p in a}
    b = np.full((n, len(views), 8), np.nan)
    block_report, shared = [], []
    traj = StringIO()
    writer = csv.writer(traj)
    writer.writerow(
        [
            "job",
            "phase",
            "block",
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
        ]
    )
    for j in tasks:
        block = j["block"]
        pe = j["pe"]
        d = depths.index(j["depth"])
        cap = j["joint_steps"]
        grid = _grid(j)
        curve = {}
        per_tree = []
        for t in grid:
            data = read(folder / "scores" / j["id"] / f"{t:06d}.json")["panels"]
            if set(data) != ({"main", "rename1", "rename2"} if t == cap else {"main"}):
                raise ValueError("Incomplete renaming checks")
            for panel, values in data.items():
                required = set(FORMATS) if j["fmt"] == "mix" else {j["fmt"]}
                if set(values) != required:
                    raise ValueError("Scored formats differ from the assigned cell")
                for f, row in values.items():
                    ok, acc = _one(row, labels)
                    ii = FORMATS.index(f)
                    localized = np.asarray(row["endpoint_hits"], dtype=bool).all((1, 2))
                    cj = float(ok[localized].mean()) if localized.any() else None
                    writer.writerow(
                        [
                            j["id"],
                            j["phase"],
                            block,
                            j["depth"],
                            pe,
                            t,
                            panel,
                            f,
                            row["J"],
                            row["acc"],
                            row["bind"],
                            cj,
                            int(localized.sum()),
                        ]
                    )
                    if panel != "main":
                        continue
                    if j["phase"] == "A" and t == cap:
                        a[pe][block, d, :, ii] = ok
                        correct[pe][block, d, :, :, ii] = acc
                    if j["phase"] in ("B", "C"):
                        curve[t] = row["J"]
                        per_tree.append(ok.astype(float))
        if j["phase"] == "A":
            continue
        if j["phase"] == "B":
            matrix = np.array(per_tree)
            b[block, :, FORMATS.index(j["fmt"])] = (
                (matrix[1:] + matrix[:-1]).T @ np.diff(grid)
            ) / (2 * cap)
        record = dict(
            job=j["id"],
            format=j["fmt"],
            **learning(curve, cap),
            threshold35=learning(curve, cap, 0.35),
            early=learning({t: v for t, v in curve.items() if t <= 32000}, 32000)["auc"],
            midpoint_64k=dict(
                **learning({t: curve[t] for t in frames(64000)}, 64000),
                J=curve[64000],
            ),
            final=curve[cap],
        )
        if training is not None:
            costs.annotate(record, curve, j, read(training / "runs" / j["id"] / "done.json"))
        elif j.get("tau") is not None or j["phase"] == "C":
            raise ValueError("Fixed-budget scoring requires training records")
        if j["phase"] == "B":
            block_report.append(record)
        else:
            shared.append(record)
    if not all(np.isfinite(x).all() for x in [*a.values(), b]):
        raise ValueError("Missing seed, depth or representation")
    config = cfg["analysis"]
    main = primary(
        {"R01": a["nope"].mean(1), "R02": a["rope"].mean(1), "R03": b},
        heights,
        cfg["seeds"]["bootstrap_seed"],
        config["bootstrap_draws"],
        config["alpha"],
    )
    extra = secondary(a, correct, heights)
    extra["B1"] = score(rules(), vector(b.mean((0, 1))), "v2")[0]
    extra["B2"] = block_report
    if training is not None:
        extra["fixed_warmup"] = costs.report(block_report, shared, n)
    out = folder / "summary"
    atomic(out / "curves.csv", traj.getvalue())
    write(out / "primary.json", main)
    write(out / "secondary.json", extra)
    lines = [
        "# Paired concept inclusion scores",
        "",
        "All assigned blocks, unfiltered. J uses all four queries.",
        "",
        "| Claim | Measure | Hits | Mean gap | Minimum gap |",
        "|---|---|---|---|---|",
    ]
    for name in ["R01", "R02", "R03"]:
        r = main[name]["point"]
        lines.append(
            f"| {name} | {'AUC' if name=='R03' else 'J'} | {r['hits']}/{r['pairs']} | {r['gap']:.4f} | {r['min_gap']:.4f} |"
        )
    for k in ["A", "B"]:
        r = main[k]
        lines += [
            "",
            f"Family {k} has intersection p = {r['intersection_p']:.6g}. Overall criterion met = {r['overall']}. All simultaneous direction bounds positive = {r['all_directions']}.",
        ]
    if training is not None:
        lines.extend(costs.markdown(extra["fixed_warmup"]))
    atomic(out / "README.md", "\n".join(lines) + "\n")
    return [out / name for name in ("README.md", "primary.json", "secondary.json", "curves.csv")]


def _check_schedule(stage, grid, tau=None):
    # An earlier 64k run can have the same job IDs as a 128k run.
    fields = ("id", "warm_steps", "joint_steps")
    plan = specs(stage) if tau is None else specs(stage, tau=tau)
    if tau is not None:
        fields += ("tau", "phase", "block", "depth", "pe", "fmt")
    expected = [tuple(j[k] for k in fields) for j in plan]
    if [tuple(j[k] for k in fields) for j in grid] != expected:
        raise ValueError("Training matrix or update budgets differ from the scoring plan")


def run(args, *, verified_digest=None):
    if not verified_digest or sha(Path(args.source) / "complete.json") != verified_digest:
        raise PermissionError("Use ./lab rq2 to verify all formal checkpoints before scoring")
    a, folder, src, up = _setup(args, "score", "confirmation")
    if a["upstream"] != verified_digest or a["decision_sha256"] != up["decision_sha256"]:
        raise ValueError("Score authorization or training receipt changed")
    with exclusive(folder / ".controller"):
        if (folder / "complete.json").exists():
            upstream(folder, "score")
            print("Scoring already complete")
            return
        gpus = devices(args.gpus)
        tau = up.get("tau")
        if up["stages"] not in (["A", "B"], ["A", "B", "P", "C"]):
            raise ValueError("Unexpected phase selection")
        if "C" in up["stages"] and tau is None:
            raise ValueError("C requires an audited fixed warm-up")
        jobs = []
        for stage in up["stages"]:
            if stage == "P":
                continue  # Binding parents have no CI training or evaluation frames.
            grid = read(src / (stage + "-jobs.json"))
            _check_schedule(stage, grid, tau)
            jobs += grid
        test_seed = study()["seeds"]["test_seed"]
        data = prepare(folder / "banks", "score", test_seed, set(read(src / "shapes.json")))
        dispatch(_evaluate, jobs, gpus, src, folder, test_seed)
        paths = []
        for j in jobs:
            for t in _grid(j):
                path = folder / "scores" / j["id"] / f"{t:06d}.json"
                if sha(path) != path.with_suffix(".digest").read_text():
                    raise ValueError("Incomplete independent scoring grid")
                paths.append(path)
        options = {"training": src} if tau is not None else {}
        paths += summarize(folder, jobs, data["test"], **options)
        complete(
            folder,
            paths + [folder / "banks/manifest.json", folder / "banks/shapes.json"],
            parent=fingerprint(up),
        )
        print("Scoring complete", folder / "summary", "receipt", sha(folder / "complete.json"))
