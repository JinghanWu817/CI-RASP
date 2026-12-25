"""Bind the study, input snapshots, prompts and receipts without editing the RQ2 release."""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from importlib import metadata
from itertools import groupby
from pathlib import Path

import numpy as np

from ci_rasp.policy import release_id
from ci_rasp.rq3.prompts import canonical
from ci_rasp.rq3.prompts import digest as sha

from .models import (
    CHECKPOINTS,
    GPU_COUNTS,
    OUTPUT_CAP,
    HERE,
    PROMPT,
    ROOT,
    SEED,
    SETTINGS,
    STUDY,
    check_mode,
    messages,
)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compute_fingerprint():
    rq2 = release_id()
    if rq2 != STUDY["rq2"] or rq2 != (ROOT / "scripts/rq2.sha256").read_text().strip():
        raise ValueError("RQ2 release fingerprint mismatch")
    appendix = {"structures.py", "probes.py", "token_sets.py", "appendix_panels.py"}
    paths = [
        ROOT / "lab-rq3",
        *HERE.glob("*.json"),
        HERE / "exclusions.sha256",
        HERE / "PROTOCOL.md",
        *(p for p in HERE.glob("*.py") if p.name not in appendix),
    ]
    return sha([rq2, {p.name: file_hash(p) for p in paths}])


def fingerprint():
    actual = compute_fingerprint()
    if actual != (HERE / "rq3.sha256").read_text("ascii").strip():
        raise ValueError("RQ3 release fingerprint mismatch")
    return actual


def save(path, data):
    write_rows(path, [data])


def write_rows(path, rows):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "staged"
        with tmp.open("w", encoding="utf8") as f:
            for row in rows:
                f.write(canonical(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)


def load(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def sealed(work, files, source):
    return dict(source=source, files={name: file_hash(work / name) for name in files})


def verify(work, meta, source):
    if (
        not meta["files"]
        or meta["source"] != source
        or any(
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or (work / name).is_symlink()
            or not (work / name).resolve().is_relative_to(work.resolve())
            for name in meta["files"]
        )
        or meta != sealed(work, meta["files"], source)
    ):

        raise ValueError("Run identity or input digest mismatch")


def authorize(stage, work, approval):
    required = {
        "prepare": ["allow_data_generation", "allow_test_access"],
        "calibrate": ["allow_inference"],
        "evaluate": ["allow_inference", "allow_test_access"],
        "report": ["allow_test_access"],
    }[stage]
    if any(STUDY["switches"][k] is not True for k in ["frozen", *required]):
        raise PermissionError("RQ3 is disabled in this draft")
    if (
        not work.is_absolute()
        or work.resolve().is_relative_to(ROOT)
        or not approval
        or approval.resolve().is_relative_to(ROOT)
    ):
        raise PermissionError("Supply private external paths")
    auth = load(approval)
    if (
        auth["approved"] is not True
        or auth["stage"] != stage
        or auth["study"] != fingerprint()
        or auth["workdir"] != str(work.resolve())
        or auth.get("rq2_run_verified") is not True
        or auth.get("license_reviewed") is not True
        or auth.get("attention_masks_verified") is not True
    ):
        raise PermissionError("Study, source or approval mismatch")
    if stage != "prepare" and file_hash(work / "input.json") != auth["manifest_sha256"]:
        raise ValueError("Unapproved manifest")
    if stage == "evaluate" and file_hash(work / "calibration.json") != auth["calibration_sha256"]:
        raise ValueError("Unapproved calibration")
    if stage == "report" and file_hash(work / "evaluation.json") != auth["evaluation_sha256"]:
        raise ValueError("Unapproved receipts")
    return auth


def validate_sources(sources):
    if any(
        not isinstance(sources.get(key), list)
        or not sources[key]
        or any(
            not isinstance(x, str) or not re.fullmatch("[0-9a-f]{20}|[0-9a-f]{32}|[0-9a-f]{64}", x)
            for x in sources[key]
        )
        for key in ("rq2", "flash")
    ):
        raise ValueError("Two complete sets of excluded shape keys required")
    return set(sources["rq2"]) | set(sources["flash"])


def device_family(devices):
    tags = {
        "NVIDIA RTX 6000 Ada Generation": "Ada",
        "NVIDIA RTX 6000 Ada": "Ada",
        "NVIDIA RTX A6000": "A6000",
    }
    if (
        len(devices) not in GPU_COUNTS
        or len(set(name for name, _ in devices)) != 1
        or any(name not in tags or not 45000 <= mib <= 50500 for name, mib in devices)
    ):
        raise ValueError("Expected 2, 3 or 4 identical 48 GB RTX 6000 Ada or RTX A6000 GPUs")
    return tags[devices[0][0]]


def identity(row, setting, root_seed=SEED):
    # Fixed tree and endpoint slots across settings, renderings, renamings and prior.
    group = [row["split"], row["panel"], row["block"], row["s"], row["t"]]
    seed = int(sha([root_seed, "decode", group])[:8], 16)
    return sha([setting, group, row["variant"], row["query"], row["kind"], row["fmt"]]), seed


def snapshot(path):
    """Fingerprint actual model shards, not a mutable HF branch name."""
    p = Path(path)
    files = {
        f.relative_to(p).as_posix(): file_hash(f)
        for f in sorted(p.rglob("*"))
        if f.is_file() and not any(k.startswith(".") for k in f.relative_to(p).parts)
    }
    if not {"config.json", "tokenizer.json"} <= files.keys() or not any(
        f.endswith(".safetensors") for f in files
    ):
        raise ValueError(f"Incomplete local checkpoint {path}")
    return sha(files)


def verify_architecture(key, config):
    text = config.get("text_config", config)
    layers = {
        "gemma26": 30,
        "gemma31": 60,
        "granite8": 40,
        "granite30": 64,
        "glm47": 47,
        "qwen36": 40,
        "qwen38": 64,
        "exaone45": 64,
    }[key]
    if text.get("num_hidden_layers") != layers:
        raise ValueError(f"Unexpected text backbone {key}")
    if key.startswith(("gemma", "exaone")):
        n, w = (5, 1024) if key.startswith("gemma") else (3, 4096)
        if (
            text.get("use_sliding_window") is False
            or text.get("sliding_window") != w
            or text.get("layer_types", [])[: n + 1]
            != ["sliding_attention"] * n + ["full_attention"]
        ):
            raise ValueError(f"Review initial local attention cone for {key}")
    elif key.startswith("qwen"):
        if text.get("linear_conv_kernel_dim") != 4 or text.get("layer_types", [])[:4] != [
            "linear_attention"
        ] * 3 + ["full_attention"]:
            raise ValueError(f"Review first convolution for {key}")
    elif text.get("sliding_window") and text.get("use_sliding_window") is not False:
        raise ValueError(f"Review full prefix assumption for {key}")


def context_limit(config):
    limit = config.get("text_config", config).get("max_position_embeddings")
    if type(limit) is not int or limit <= 0:
        raise ValueError("Missing checkpoint text context limit")
    return limit


def check_registry(registry):
    if set(registry) != set(CHECKPOINTS):
        raise ValueError("All eight checkpoints required")
    for k, m in registry.items():
        if (
            m["repo"] != CHECKPOINTS[k]
            or not re.fullmatch("[0-9a-f]{40}", m["revision"])
            or not Path(m["path"]).is_absolute()
            or not m["license"]
            or type(m["width"]) is not int
            or m["width"] < 1
            or type(m.get("engine_width", m["width"])) is not int
            or not 1 <= m.get("engine_width", m["width"]) <= m["width"]
            or m["sha256"] != snapshot(m["path"])
        ):
            raise ValueError(f"Unverified snapshot for {k}")
        verify_architecture(k, load(Path(m["path"]) / "config.json"))


def versions():
    return {
        p: metadata.version(p)
        for p in ("numpy", "scipy", "transformers", "tokenizers", "torch", "vllm")
    }


def local_tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not tok.is_fast or not tok.get_chat_template():
        raise ValueError("Fast tokenizer with native template required")
    return tok


def first_format(batch, replicas, seed):
    """Alternate within each logical queue, balancing 19 A-first and 19 H-first."""
    if not 1 <= batch <= 38 or replicas not in (2, 4):
        raise ValueError("Unexpected H4 assignment")
    i = batch - 1
    return ("A", "H")[(seed + i // replicas + i % replicas) % 2]


class Audit:
    """Render without answer access and annotate the whole matched block together."""

    def __init__(self, tokenizers, *, root_seed=SEED):
        self.root_seed = root_seed
        self.tokenizers = tokenizers
        self.dictionaries = {}
        self.checked = set()

    def one(self, row, name, match_only=False):
        from . import tokens

        s = SETTINGS[name]
        tokenizer = self.tokenizers[s.key]
        msg, body = messages(row)
        if name not in self.checked:
            check_mode(
                s,
                tokenizer.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True, **s.template
                ),
            )
            self.checked.add(name)
        key = (s.name, row["fmt"])
        dictionary = None
        if row["panel"] == "natural" and s.family == "qwen" and row["fmt"] in ("H", "MD", "JI"):
            if key not in self.dictionaries:
                self.dictionaries[key] = tokens.calibrate(
                    tokenizer, row["fmt"], PROMPT, s.template
                )
            dictionary = self.dictionaries[key]
        ids, info = tokens.encode(
            tokenizer,
            msg,
            body,
            dict(row, setting=name),
            s.template,
            dictionary=dictionary,
            match_only=match_only,
        )
        if match_only:
            info["_ids"] = ids
        return info

    def block(self, items, settings):
        from .tokens import annotate

        expanded = []
        for row in items:
            for s in settings:
                if not s.accepts(row):
                    continue
                uid, seed = identity(row, s.name, self.root_seed)
                item = dict(row, setting=s.name, id=uid, seed=seed, **self.one(row, s.name))
                if row["panel"] == "extra":
                    item["first"] = first_format(row["batch"], s.shards, self.root_seed)
                expanded.append(item)
        annotate(expanded)
        return expanded


def manifest_rows(items, audit, settings):
    seen = set()
    for key, block in groupby(items, key=lambda x: (x["panel"], x["block"])):
        if key in seen:
            raise ValueError("Noncontiguous block")
        seen.add(key)
        yield from audit.block(block, settings)


def design_audit(rows):
    """Count logical questions once, retaining each tokenizer's own coordinates."""
    questions = {}
    panels = defaultdict(list)
    stats = defaultdict(list)
    for r in rows:
        k = r["panel"], r["block"], r["variant"], r["query"]
        v = r["src"], r["dst"], r["shape"], r["answer"], r["seed"]
        if k not in questions:
            panels[r["panel"]].append(r)
        if questions.setdefault(k, v) != v:
            raise ValueError(f"Question changed between renderings {k}")
        if r["fmt"] != "prior":
            stats[
                "/".join(
                    [r["setting"], r["panel"], *([r["view"]] if "view" in r else []), r["fmt"]]
                )
            ].append(r)

    def profile(v):
        return dict(
            questions=len(v),
            blocks=len({r["block"] for r in v}),
            truth=dict(Counter(r["answer"] for r in v)),
            frequencies={
                key: dict(Counter(str(r[key]) for r in v))
                for key in (
                    "src",
                    "dst",
                    "s",
                    "t",
                    "r",
                    "h",
                    "span",
                    "lca",
                    "dist",
                    "kind",
                    "side",
                    "src_depth",
                    "dst_depth",
                )
                if key not in ("src", "dst") or v[0]["panel"] != "ncbi"
            },
        )

    def quantiles(values):
        return [float(x) for x in np.quantile(values, [0, 0.5, 0.95, 1])]

    return dict(
        panels={k: profile(g) for k, g in panels.items()},
        quantiles=[0, 0.5, 0.95, 1],
        tokens={
            k: dict(
                n=len(g),
                length=quantiles([r["L"] for r in g]),
                span=quantiles([r["distance"] for r in g]),
                query_to_source=quantiles([r["q_s"][0] - r["b_s"][0] for r in g]),
                query_to_target=quantiles([r["q_t"][0] - r["b_t"][0] for r in g]),
            )
            for k, g in stats.items()
        },
    )


def validate_matrix(rows, cal, nt, root_seed=SEED):
    """Reject holes and substitutions, including paired views with shifted endpoints."""
    from ci_rasp.formats import FORMATS

    views, questions, batches = defaultdict(set), {}, defaultdict(list)
    counts = Counter()
    ids = set()
    for r in rows:
        s = SETTINGS[r["setting"]]
        if r["id"] in ids or r["split"] != ("calibration" if cal else "test") or not s.accepts(r):
            raise ValueError("Duplicate, foreign split or unplanned setting")
        ids.add(r["id"])
        counts[s.name, r["panel"]] += 1
        if r["panel"] == "extra":
            batches[s.name, r["batch"]].append(r)
        if r["panel"] != "ncbi":
            continue
        key = (r["block"], r["query"])
        props = r["s"], r["t"], r["answer"], r["seed"], r["shape"], r["parent_taxid"]
        if questions.setdefault(key, props) != props:
            raise ValueError("Unpaired taxonomic question or decoding seed")
        views[key].add((s.name, r["view"], r["fmt"]))
    if counts != {
        (s.name, p): n for s in SETTINGS.values() for p, n in s.counts(cal, trees=nt).items()
    }:
        raise ValueError("Incorrect B1 request allocation")
    expected = {
        (s.name, v, f)
        for s in SETTINGS.values()
        for v in s.external_views()
        for f in (("prior",) if v == "prior" else FORMATS)
    }
    if len(views) != (4 if cal else nt) * 4 or any(group != expected for group in views.values()):
        raise ValueError("Incomplete paired NCBI views")
    if not cal:
        for s in SETTINGS.values():
            if s.on:
                for i in range(1, 39):
                    batch = batches[s.name, i]
                    if (
                        len(batch) != 200
                        or len({r["block"] for r in batch}) != 25
                        or Counter(r["h"] for r in batch) != {h: 40 for h in range(4, 9)}
                        or {r["first"] for r in batch} != {first_format(i, s.shards, root_seed)}
                    ):
                        raise ValueError("Unbalanced H4 timing pair")


def prepare(work, auth):
    from .architecture import frozen_groups, input_support
    from .panels import generate
    from . import ncbi

    for key in ["registry", "exclusions"]:
        if file_hash(auth[key]) != auth[key + "_sha256"]:
            raise ValueError(f"Unverified {key}")
    registry = load(auth["registry"])
    check_registry(registry)
    excluded = validate_sources(load(auth["exclusions"]))
    tokenizers = {k: local_tokenizer(m["path"]) for k, m in registry.items()}
    audit = Audit(tokenizers)
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use a new study directory")
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    sizes = {}
    # Reserve natural and paired trees first. Exclusions are also applied to both NCBI splits.
    native = {cal: list(generate(SEED, cal, excluded)) for cal in (True, False)}
    dump = Path(auth["ncbi_zip"])
    if not dump.is_absolute() or dump.resolve().is_relative_to(ROOT):
        raise ValueError("Provide the pinned NCBI snapshot outside the repository")
    catalog, taxonomy = ncbi.build(dump, SEED, excluded)
    save(work / "taxonomy.json", taxonomy)
    paths.append("taxonomy.json")
    nt = taxonomy["test_trees"]
    for cal in (True, False):
        split = "calibration" if cal else "test"
        items = native.pop(cal) + list(ncbi.generate(catalog, cal))
        rows = list(manifest_rows(items, audit, SETTINGS.values()))
        validate_matrix(rows, cal, nt)
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Non-unique request")
        for i, (key, s) in enumerate(SETTINGS.items()):
            part = [r for r in rows if r["setting"] == key]
            if Counter(r["panel"] for r in part) != s.counts(cal, trees=nt):
                raise ValueError(f"Incomplete panel {split} {key}")
            np.random.default_rng([SEED, 301, int(cal), i]).shuffle(part)
            cfg = load(Path(registry[s.key]["path"]) / "config.json")
            if max(r["L"] for r in part) + OUTPUT_CAP > context_limit(cfg):
                raise ValueError(f"{key}: insufficient context, do not truncate the tree")
            name = f"{split}-{key}.jsonl"
            write_rows(work / name, part)
            paths.append(name)
            sizes[name] = dict(n=len(part), max_length=max(r["L"] for r in part))
        save(work / f"{split}-audit.json", design_audit(rows))
        paths.append(f"{split}-audit.json")
        if not cal:
            save(
                work / "support.json",
                dict(
                    architecture=input_support(rows),
                    groups=frozen_groups(rows),
                ),
            )
            paths.append("support.json")
        del part, rows
    templates = {k: sha(tok.get_chat_template()) for k, tok in tokenizers.items()}
    meta = dict(
        inputs=sealed(work, paths, fingerprint()),
        sizes=sizes,
        ncbi_trees=nt,
        models=registry,
        templates=templates,
        versions=versions(),
        exclusions=auth["exclusions_sha256"],
    )
    save(work / "input.json", meta)
