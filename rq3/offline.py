"""Full-size independent CPU fixtures. Emit only audits, never runnable manifests."""

import argparse
import json
import multiprocessing as mp
import os
import time

from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from . import architecture, panels, ncbi, exclusions, upstream
from .models import OUTPUT_CAP, CHECKPOINTS, SETTINGS, STUDY, parse, G_START, G_END
from .workflow import (
    Audit,
    context_limit,
    validate_matrix,
    design_audit,
    file_hash,
    fingerprint,
    load,
    local_tokenizer,
    save,
    verify_architecture,
    validate_sources,
)

FIXTURE_SEED = 927151


def _input_hashes():
    from .models import HERE

    return {
        p: file_hash(HERE / p)
        for p in (
            "__init__.py",
            "study.json",
            "workflow.py",
            "offline.py",
            "panels.py",
            "tree_core.py",
            "models.py",
            "tokens.py",
            "ncbi.py",
            "ncbi_roots.json",
            "exclusions.py",
            "exclusions.json",
            "exclusions.sha256",
            "upstream.json",
            "architecture.py",
            "inference.py",
        )
    }


def _validated(index, cache):
    if index != upstream.pins() or set(index) != CHECKPOINTS.keys():
        raise ValueError("Expected one pinned tokenizer per model")
    paths = {}
    for key, item in index.items():
        folder = cache / key / item["revision"]
        if (
            item["repo"] != CHECKPOINTS[key]
            or not {"tokenizer.json", "config.json"} <= item["files"].keys()
        ):
            raise ValueError(key)
        actual = {p.name for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")}
        if actual != item["files"].keys():
            raise ValueError((key, actual ^ item["files"].keys()))
        for name, expected in item["files"].items():
            if file_hash(folder / name) != expected:
                raise ValueError(f"Changed cached asset {key}/{name}")
        verify_architecture(key, load(folder / "config.json"))
        paths[key] = folder
    return paths


def _worker(task):
    key, path, blocks = task
    tick = time.monotonic()
    settings = [s for s in SETTINGS.values() if s.key == key]
    tokenizer = local_tokenizer(path)
    audit = Audit({key: tokenizer}, root_seed=FIXTURE_SEED)
    limit = context_limit(load(path / "config.json"))
    for s in settings:
        if s.on:
            text = (G_START + "\n" + G_END if s.family == "gemma" else "\n</think>") + "\n\nYes"
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            ans = parse(s, tokenizer, ids, "stop", {tokenizer.eos_token_id})
            if (ans["T"], ans["O"], ans["label"]) != (0, len(ids), "Yes"):
                raise ValueError(f"Empty channel regression in {s.name}")
    rows, passive = [], []
    measures = Counter()
    for i, block in enumerate(blocks):
        active = audit.block(block, settings)
        if block[0]["panel"] == "ncbi" and not active and block[0]["split"] == "test":
            # Width-only study of the other six backbones. No request ID or seed is issued.
            for r in block:
                if r["view"] == "scientific":
                    for s in settings:
                        passive.append(dict(r, setting=s.name, **audit.one(r, s.name)))
        for r in active:
            if r["fmt"] != "prior":
                measures["tree_prompts"] += 1
                measures["openings"] += len(r["names"])
                measures["closings"] += len(r["names"]) if r["fmt"] in ("N", "NH") else 0
            measures["query_names"] += 2
            if r["L"] + OUTPUT_CAP > limit:
                raise ValueError("Insufficient context after reserving maximum output")
            for name in ("marks", "levels", "names", "events", "projections", "_ids"):
                r.pop(name, None)
            rows.append(r)
    if audit.checked != {s.name for s in settings}:
        raise ValueError(f"Missing template check in {key}")
    named = [r for r in rows if r.get("view") == "scientific" and r["split"] == "test"]
    stats = _widths(named or passive, limit, bool(named))
    print(key, "done", len(rows), "rows", round(time.monotonic() - tick, 2), "s", flush=True)
    return rows, stats, measures


def _widths(rows, limit, scheduled):
    from ci_rasp.formats import FORMATS

    groups = defaultdict(list)
    for r in rows:
        groups[r["setting"], r["fmt"]].append(r)
    output = defaultdict(dict)
    for (key, fmt), group in groups.items():

        def profile(v):
            med, p95, high = np.quantile(v, [0.50, 0.95, 1])
            return dict(median=float(med), p95=float(p95), maximum=int(high))

        length = profile([r["L"] for r in group])
        margin = limit - length["maximum"] - OUTPUT_CAP
        if margin < 0:
            raise ValueError(f"Cannot fit all encoded names for {key}")
        output[key][fmt] = dict(
            n=len(group),
            scheduled=scheduled,
            I=length,
            span=profile([r["distance"] for r in group]),
            name_width=profile(
                [r[k][1] - r[k][0] for r in group for k in ("b_s", "b_t", "q_s", "q_t")]
            ),
            context=limit,
            output_cap=OUTPUT_CAP,
            remaining_after_cap=margin,
        )
    if any(set(z) != set(FORMATS) for z in output.values()):
        raise ValueError("Missing scientific-name format")
    return dict(output)


def _summarize(rows, cal, nt):
    validate_matrix(rows, cal, nt, root_seed=FIXTURE_SEED)
    sizes = {}
    for name, s in SETTINGS.items():
        sub = [r for r in rows if r["setting"] == name]
        sizes[name] = dict(
            n=len(sub),
            maximum=max(r["L"] for r in sub),
            panels=Counter(r["panel"] for r in sub),
            views=Counter(r["view"] for r in sub if r["panel"] == "ncbi"),
            timing_batches=len({r["batch"] for r in sub if r["panel"] == "extra"}),
            heights=Counter(r["h"] for r in sub if r["panel"] == "natural"),
        )
    return dict(
        n=len(rows),
        sizes=sizes,
        architecture=architecture.input_support(rows),
        groups=architecture.frozen_groups(rows) if not cal else None,
        design=design_audit(rows),
    )


def _roundtrips(rows):
    seen = set()
    for r in rows:
        if r["view"] == "prior":
            continue
        key = r["block"], r["view"], r["fmt"]
        if key in seen:
            continue
        seen.add(key)
        if ncbi.parse(ncbi.render(r), r["fmt"]) != (tuple(r["levels"]), tuple(r["names"])):
            raise ValueError("External format round trip failed")
    return len(seen)


def run(index_path, cache, out, jobs, dump):
    if jobs < 1 or FIXTURE_SEED == STUDY["seed"]:
        raise ValueError("Expected an independent fixture seed and at least one CPU worker")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    source = _input_hashes()
    fingerprint()
    start = time.monotonic()
    index = load(index_path)
    paths = _validated(index, cache)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "sources.json", index)
    history = exclusions.verify()
    blocks, excluded = [], validate_sources(load(exclusions.FILE))
    for cal in (True, False):
        items = panels.generate(FIXTURE_SEED, cal, excluded)
        blocks.extend(list(g) for _, g in groupby(items, key=lambda r: r["block"]))
    catalog, report = ncbi.build(dump, FIXTURE_SEED, excluded)
    save(out / "taxonomy.json", report)
    nt = report["test_trees"]
    if (
        report["selected"] != {str(k): v for k, v in ncbi.QUOTAS.items()}
        or not report["matches_reference"]
    ):
        raise ValueError("Offline cohort differs from the fixed target")
    roundtrips = {}
    for cal in (True, False):
        items = list(ncbi.generate(catalog, cal))
        roundtrips["calibration" if cal else "test"] = _roundtrips(items)
        blocks.extend(list(g) for _, g in groupby(items, key=lambda r: r["block"]))
    if roundtrips != {"test": nt * 24, "calibration": 4 * 24}:
        raise ValueError("Missing external tree round trip")
    print(
        "Independent blocks",
        len(blocks),
        "unique shapes",
        len(excluded) - history["unique"],
        roundtrips,
        flush=True,
    )
    rows = defaultdict(list)
    lengths = {}
    measures = Counter()
    # Longest jobs first. No dictionary sharing across thinking modes.
    tasks = [
        (k, paths[k], blocks)
        for k in (
            "qwen36",
            "granite8",
            "gemma26",
            "qwen38",
            "glm47",
            "granite30",
            "gemma31",
            "exaone45",
        )
    ]
    with mp.get_context("spawn").Pool(jobs, maxtasksperchild=1) as pool:
        for batch, width, count in pool.imap_unordered(_worker, tasks, chunksize=1):
            for r in batch:
                rows[r["split"]].append(r)
            lengths.update(width)
            measures.update(count)
    if set(lengths) != set(SETTINGS) or any(
        z["n"] != nt * 4 for v in lengths.values() for z in v.values()
    ):
        raise ValueError("Incomplete width check")
    save(out / "scientific-lengths.json", lengths)
    totals = {}
    for split in ("calibration", "test"):
        data = _summarize(
            sorted(rows.pop(split), key=lambda r: (r["setting"], r["block"], r["id"])),
            split == "calibration",
            nt,
        )
        save(out / f"{split}.json", data)
        totals[split] = data["n"]
    if source != _input_hashes():
        raise RuntimeError("Source changed during audit")
    save(
        out / "checks.json",
        dict(
            seed=FIXTURE_SEED,
            localization=measures,
            roundtrips=roundtrips,
            history_exclusions=True,
            history=history,
            n=totals,
            shapes=len(excluded) - history["unique"],
            input_files=source,
            source=fingerprint(),
            seconds=time.monotonic() - start,
            files={p.name: file_hash(p) for p in out.glob("*.json")},
        ),
    )
    print("Done", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "cache", "out", "ncbi"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.index, args.cache, args.out, args.jobs, args.ncbi)
