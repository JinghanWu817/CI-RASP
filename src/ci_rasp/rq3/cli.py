"""Offline preparation, explicit local inference and independent scoring."""

from collections import Counter
from itertools import chain
from pathlib import Path
import json

from ..policy import ROOT, child_seed, require_approval, study
from ..storage import read, write, sha, fingerprint
from .prompts import tree_items, read_items, write_items
from .client import collect, read_receipts
from .public import public_items


def register(subparsers):
    parser = subparsers.add_parser("rq3", help="LLM evaluation on the local host")
    parser.set_defaults(func=execute)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("plan", help="Show request counts without reading data")
    for command in ("prepare", "public", "run", "score"):
        sub = commands.add_parser(command)
        sub.add_argument("--approval", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
        if command == "prepare":
            sub.add_argument("--bank", required=True, type=Path)
        if command == "public":
            sub.add_argument("--directory", required=True, type=Path)
            sub.add_argument("--panel", required=True, choices=("hibench", "branching", "schema"))
        if command in ("run", "score"):
            sub.add_argument("--manifest", required=True, type=Path)
        if command == "run":
            sub.add_argument("--setting", required=True, type=Path)
            sub.add_argument(
                "--serve-local",
                action="store_true",
                required=True,
                help="Send requests to an already running local server",
            )
            sub.add_argument("--port", type=int, default=8000)
            sub.add_argument("--concurrency", type=int, default=4)
        if command == "score":
            sub.add_argument("--receipts", required=True, type=Path)
            sub.add_argument("--tokenizer", type=Path)


def check_size(items, config):
    counts = Counter(r["panel"] for r in items)
    native = {"tree": config["tree_blocks"] * 32, "paired": config["paired_blocks"] * 32}
    if counts == native:
        return False
    if counts in ({"hibench": 354}, {"branching": 1972, "branching_xml": 944}):
        return True
    if set(counts) == {"schema"} and 0 < counts["schema"] <= 800:
        return True
    raise ValueError(f"Panel request counts differ from reviewed design: {counts}")


def execute(args):
    files = ROOT / "configs"
    config = read(files / "rq3_matrix.json")
    if args.operation == "plan":
        n = 32 * (config["tree_blocks"] + config["paired_blocks"])
        k = sum(m["public_extension"] for m in config["models"])
        print(
            json.dumps(
                dict(**config, core_calls=n * len(config["models"]), public_max=4070 * k), indent=2
            )
        )
        return
    approval = require_approval(args.approval, "rq3")
    identity = {k: approval[k] for k in ("release", "run_id")}
    if args.output.resolve().is_relative_to(ROOT):
        raise ValueError("Keep RQ3 outputs outside the repository")
    rq3_seed = study()["seeds"]["rq3_seed"]
    if args.operation in ("prepare", "public"):
        seed = child_seed(rq3_seed, 1)  # Child 0 is reserved for the tree banks.
        if args.operation == "prepare":
            from ..banks import load_banks
            from ..data import validate

            origin = read(args.bank.parent / "identity.json")
            if origin.get("stage") != "rq3" or origin.get("approval") != fingerprint(approval):
                raise ValueError("Bank is not from this RQ3 run")
            meta = read(args.bank / "manifest.json")
            if (
                set(meta["counts"]) != {"llm", "llm_pairs"}
                or not {"llm.jsonl", "llm_pairs.jsonl"} <= meta["files"].keys()
            ):
                raise ValueError("Expected a dedicated RQ3 bank")
            bank = load_banks(args.bank)
            for split, views in bank.items():
                validate(views, split)
            prompt = read(files / "rq3_prompt.json")
            items = list(
                chain(tree_items(bank["llm"], prompt), tree_items(bank["llm_pairs"], prompt, True))
            )
        else:
            items = list(
                public_items(args.directory, read(files / "rq3_sources.json"), args.panel, seed)
            )
        check_size(items, config)
        n = write_items(args.output, items, seed)
        write(
            args.output.with_name(args.output.name + ".meta.json"),
            dict(approval=fingerprint(approval), sha256=sha(args.output)),
        )
        print(n, "requests written")
        return
    origin = read(args.manifest.with_name(args.manifest.name + ".meta.json"))
    if origin != dict(approval=fingerprint(approval), sha256=sha(args.manifest)):
        raise ValueError("Manifest checksum or RQ3 approval mismatch")
    items = read_items(args.manifest)
    extension = check_size(items, config)
    if args.operation == "run":
        if not args.serve_local:
            raise PermissionError("Require explicit --serve-local")
        setting = read(args.setting)
        eligible = [
            m
            for m in config["models"]
            if m["model"] == setting["model"]
            and m["mode"] == setting["mode"]
            and (not extension or m["public_extension"])
        ]
        if not eligible:
            raise ValueError("Model setting unavailable for this panel")
        setting.update(identity)
        print(collect(items, setting, args.output, args.port, args.concurrency))
        return
    from .metrics import distances, summarize

    if args.output.exists():
        raise FileExistsError(args.output)
    meta, receipts = read_receipts(args.receipts, items)
    if not all(meta["setting"].get(k) == v for k, v in identity.items()):
        raise ValueError("Receipts and approval disagree")
    measure = distances(args.tokenizer, meta["setting"]) if args.tokenizer else None
    summary = summarize(items, receipts, measure=measure, seed=child_seed(rq3_seed, 2))
    write(args.output, dict(meta=meta, panels=summary))
    print(args.output)
