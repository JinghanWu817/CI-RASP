"""Create deterministic, non-overlapping data in a private workspace."""

from pathlib import Path
from collections import Counter
from .policy import child_seed, study
from .storage import load_views, save_views, sha, write, read, verify, fingerprint
from .formats import FORMATS, render, parse, encode

SPLITS = {
    "development": ("train", "dev", "dev4", "fresh"),
    "score": ("test",),
    "rq3": ("llm", "llm_pairs"),
}


def audit_surfaces(views):
    for view in views:
        for fmt in FORMATS:
            text = render(view, fmt)
            if parse(text, fmt) != (view.levels, view.names):
                raise ValueError("Representation changed the KB")
            encode(view, fmt)


def load_banks(folder):
    meta = read(folder / "manifest.json")
    verify(folder, meta["files"])
    splits = set(meta["counts"])
    allowed = [
        set(v) | ({"alternate"} if k == "development" else set()) for k, v in SPLITS.items()
    ]
    if splits not in allowed or set(meta["files"]) != {k + ".jsonl" for k in splits} | {
        "shapes.json"
    }:
        raise ValueError("Incomplete or mixed bank")
    data = {key: load_views(folder / (key + ".jsonl")) for key in meta["counts"]}
    if any(len(rows) != meta["counts"][key] for key, rows in data.items()):
        raise ValueError("Incorrect bank size")
    return data


def prepare(folder: Path, stage, seed, prior=None):
    """Create new splits only in the requested role. The CLI verifies approval first."""
    from .data import generate, shape_key, alternate, validate

    if stage not in SPLITS:
        raise ValueError("Unsupported data role")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    prior = set(prior or ())
    ident = fingerprint([stage, seed, study()["data"], sorted(prior)])
    if manifest.exists():
        if read(manifest)["identity"] != ident:
            raise ValueError("Refusing to mix banks")
        return load_banks(folder)
    counts = study()["data"]
    excluded = set(prior)
    banks = {}
    for index, split in enumerate(SPLITS[stage]):
        count = 2 * counts["paired"] if split == "llm_pairs" else counts[split]
        batch = generate(split, count, child_seed(seed, 0, index), excluded)
        validate(batch, split)
        keys = {shape_key(v.levels) for v in batch}
        if len(batch) != count or keys & prior:
            raise ValueError("Unexpected bank size or split leakage")
        prior.update(keys)
        excluded.update(keys)
        audit_surfaces(batch)
        banks[split] = batch
    if stage == "development":
        banks["alternate"] = alternate(banks["train"], child_seed(seed, 1))
        if len(banks["alternate"]) != len(banks["train"]):
            raise ValueError("Invalid alternate schedule")
        audit_surfaces(banks["alternate"])
    for split, views in banks.items():
        save_views(folder / (split + ".jsonl"), views)
    write(folder / "shapes.json", sorted(excluded))
    files = {k + ".jsonl": sha(folder / (k + ".jsonl")) for k in banks}
    files["shapes.json"] = sha(folder / "shapes.json")
    write(
        manifest,
        dict(
            identity=ident,
            files=files,
            counts={k: len(v) for k, v in banks.items()},
            classes={k: dict(Counter(v.kind for v in vs)) for k, vs in banks.items()},
        ),
    )
    return banks
