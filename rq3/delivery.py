"""Produce a small, private handoff. Never recursively archive the work directory."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from .models import CHECKPOINTS, SETTINGS, OUTPUT_CAP, WARNING_CODES
from .workflow import file_hash

STAGES = (
    "preflight",
    "download",
    "smoke",
    "prepare",
    "calibrate",
    "evaluate",
    "report",
    "package",
)
METRICS = {
    "n",
    "invalid",
    "missing",
    "truncated",
    "parse_rate",
    "refusal_rate",
    "refusals",
    "p99_O",
    "peak_gb",
    "ttft",
    "latency_seconds",
    "batch_wall_seconds",
    "retries",
    "seconds_per_completion",
    "throughput_per_second",
    "max_input",
    "verified_inputs",
    "missing_thought_count",
    "unexpected",
    "language_model_only",
    "replica",
    "cap",
    "context",
    "load_peak_gib",
    "load_seconds",
    "engine_width",
    "output_cap",
    "capacity_input",
    "capacity_output",
    "capacity_seconds",
    "capacity_peak_gib",
    "normal_stop",
    "normal_stop_invalid",
    "normal_stop_parse_rate",
    "truncated_open",
    "truncated_closed",
    "truncated_unknown",
    "truncated_off",
    "repetition",
    "all_invalid",
}


def _metrics(record):
    from ci_rasp.formats import FORMATS

    def values(obj):
        return {
            k: v
            for k, v in obj.items()
            if k in METRICS and type(v) in (bool, float, int, type(None))
        }

    out = values(record)
    out["warnings"] = sorted(set(record.get("warnings", ())) & set(WARNING_CODES))
    for key in ("tree", "prior"):
        if isinstance(record.get(key), dict):
            out[key] = values(record[key])
    out["by_format"] = {
        fmt: values(v) for fmt, v in record.get("by_format", {}).items() if fmt in FORMATS
    }
    if "panels" in record:
        out["panels"] = {
            key: _metrics(group)
            for key, group in record["panels"].items()
            if key
            in {
                "natural",
                "paired",
                "extra",
                "ncbi/anonymous",
                "ncbi/scientific",
                "ncbi/permuted",
                "ncbi/prior",
            }
        }
    out.setdefault("unexpected", int(record.get("channels", {}).get("unexpected", 0)))
    return out


def smoke_summary(doc):
    return [
        dict(setting=r["name"], **_metrics(r))
        for r in doc.get("replicas", {}).values()
        if r.get("name") in SETTINGS
    ]


def calibration_summary(doc):
    result = {}
    for key, w in doc["weights"].items():
        if key in CHECKPOINTS:
            result[key] = dict(
                passed=w["decision"] == "PASS",
                cap=int(w["cap"]),
                transitions=[w["decision"]],
                rounds={
                    cap: {k: _metrics(r) for k, r in table.items() if k in SETTINGS}
                    for cap, table in w["rounds"].items()
                    if cap == str(OUTPUT_CAP)
                },
            )
    return result


def evaluation_summary(doc):
    return {
        key: _metrics(rec)
        for key, rec in doc["weights"].items()
        if key.partition("/")[0] in ("off", "natural", "extra", "ncbi")
        and key.partition("/")[2] in SETTINGS
    }


def _json(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def verify_package(path):
    """Verify both the outer digest and the exact inner file list."""
    checksum = path.with_suffix(".zip.sha256")
    if checksum.read_text() != f"{file_hash(path)}  {path.name}\n":
        raise ValueError("Return archive digest mismatch")
    with ZipFile(path) as archive:
        expected = {"status.json", "technical.json", "events.log"}
        if json.loads(archive.read("status.json"))["status"] == "COMPLETE":
            expected.update(("summary.md", "results.json"))
        names = archive.namelist()
        if len(names) != len(expected) + 1 or set(names) != expected | {"SHA256SUMS"}:
            raise ValueError("Unexpected return files")
        manifest = "".join(f"{_digest(archive.read(k))}  {k}\n" for k in sorted(expected))
        if manifest != archive.read("SHA256SUMS").decode():
            raise ValueError("Invalid inner manifest")
    return checksum


def package(work, status, technical, events):
    """Only structured metrics and the two verified aggregate reports leave this boundary."""
    outcome = status["status"]
    if outcome not in ("COMPLETE", "REVIEW", "INTERRUPTED"):
        raise ValueError("Unexpected outcome")
    files = {
        "status.json": _json(status),
        "technical.json": _json(technical),
        "events.log": "".join(
            f"{e['stage']} {e['event']} {e['seconds']:.3f}s\n" for e in events
        ).encode(),
    }
    if outcome == "COMPLETE":
        for name in ("summary.md", "results.json"):
            item = work / "study" / name
            if item.is_symlink() or not item.is_file():
                raise ValueError("Missing aggregate report")
            files[name] = item.read_bytes()
    files["SHA256SUMS"] = "".join(f"{_digest(files[k])}  {k}\n" for k in sorted(files)).encode()
    path = work / f"rq3-{outcome}.zip"
    with TemporaryDirectory(dir=work) as tmp:
        zipped = Path(tmp) / path.name
        with ZipFile(zipped, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, payload in sorted(files.items()):
                archive.writestr(name, payload)
        checksum = zipped.with_suffix(".zip.sha256")
        checksum.write_text(f"{file_hash(zipped)}  {path.name}\n")
        verify_package(zipped)
        os.replace(zipped, path)
        os.replace(checksum, path.with_suffix(".zip.sha256"))
    verify_package(path)
    return path
