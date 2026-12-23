"""Read-only Hub probes and resumable snapshot staging for the one-command RQ3 run.

Keep the model libraries offline. Only this bootstrap client requests public
release metadata, the exact model files and the monthly taxonomy archive.
"""

import hashlib
import inspect
import json
import os
import re
import shutil
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ci_rasp.rq3.prompts import digest

from . import ncbi, workflow
from .models import CHECKPOINTS, HERE

HUB = "https://huggingface.co"
INDEX = "model.safetensors.index.json"
PROCESSORS = {
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
}
RESERVE = 64 * 2**30
ARCHIVE_BYTES = 80559289


class UpstreamError(RuntimeError):
    """Only fixed error identifiers and known model aliases reach diagnostics."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def pins():
    data = workflow.load(HERE / "upstream.json")
    if set(data) != set(CHECKPOINTS):
        raise UpstreamError("UPSTREAM_PIN_SET")
    for k, ref in data.items():
        files = ref["files"]
        if (
            ref["repo"] != CHECKPOINTS[k]
            or not re.fullmatch("[0-9a-f]{40}", ref["revision"])
            or not {"config.json", "tokenizer.json", "chat_template.jinja"} <= files.keys()
            or any(
                not re.fullmatch(r"[a-z0-9_]+\.(txt|json|jinja)", n)
                or not re.fullmatch("[0-9a-f]{64}", h)
                for n, h in files.items()
            )
        ):
            raise UpstreamError("UPSTREAM_PIN_" + k.upper())
    return data


def ncbi_path(work):
    return Path(work) / "assets" / ncbi.SNAPSHOT


def _runtime():
    from .controller import _hardware

    try:
        import pynvml as nv

        hw, uuids = _hardware()
        nv.nvmlInit()
        try:
            actual = [nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByUUID(u)) for u in uuids]
            driver = nv.nvmlSystemGetDriverVersion()
        finally:
            nv.nvmlShutdown()
    except Exception:
        raise UpstreamError("CUDA_NVML_ALLOCATION") from None
    text = lambda x: x.decode() if isinstance(x, bytes) else x
    if [text(x).lower() for x in actual] != [u.lower() for u in uuids]:
        raise UpstreamError("CUDA_NVML_UUID_MISMATCH")
    # Resolve the installed implementation, including editable builds and backports.
    try:
        from vllm import LLM
        from vllm.engine.arg_utils import EngineArgs

        versions = workflow.versions()
        args = inspect.signature(EngineArgs).parameters
        llm = inspect.signature(LLM.__init__).parameters
    except Exception:
        raise UpstreamError("VLLM_IMPORT") from None
    if not re.match(r"^\d+\.\d+", hw["cuda"] or "") or not re.match(
        r"^\d+\.\d+", versions["vllm"]
    ):
        raise UpstreamError("CUDA_VLLM_VERSION")
    if "language_model_only" not in args or not (
        "language_model_only" in llm or any(p.kind == p.VAR_KEYWORD for p in llm.values())
    ):
        raise UpstreamError("VLLM_LANGUAGE_MODEL_ONLY")
    return dict(
        **hw, uuids=uuids, versions=versions, driver=text(driver), language_model_only=True
    )


class _SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise UpstreamError("INSECURE_ASSET_REDIRECT")
        nxt = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nxt is not None and newurl.startswith(HUB + "/") and req.has_header("Authorization"):
            nxt.add_unredirected_header("Authorization", req.get_header("Authorization"))
        return nxt


def _hub_token():
    return os.environ.get("HF_TOKEN", "").strip() or os.environ.get(
        "HUGGING_FACE_HUB_TOKEN", ""
    ).strip()


def _open(url, timeout, offset=0):
    req = Request(url, headers={"Accept-Encoding": "identity"})
    if url.startswith(HUB + "/") and (token := _hub_token()):
        req.add_unredirected_header("Authorization", "Bearer " + token)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    return build_opener(_SecureRedirect).open(req, timeout=timeout)


@dataclass(frozen=True)
class _File:
    url: str
    path: Path
    size: int
    sha256: str | None
    git: str | None = None

    @property
    def partial(self):
        return self.path.with_name("." + self.path.name + ".part")


def _inventory(work, k, ref):
    """Read commit-specific sizes and authoritative LFS SHA-256 digests."""
    alias = k.upper()
    repo, rev = ref["repo"], ref["revision"]
    prefix = f"{HUB}/api/models/{repo}"
    # The Hub checks repository access for both anonymous and authenticated clients.
    try:
        with _open(prefix + "/auth-check", 8) as r:
            if r.status != 200:
                raise UpstreamError("HF_ACCESS_" + alias)
    except HTTPError as e:
        e.close()
        raise UpstreamError(
            ("HF_ACCESS_" if e.code in (401, 403, 404) else "HF_NETWORK_") + alias
        ) from None
    except Exception:
        raise UpstreamError("HF_ACCESS_" + alias) from None
    try:
        with _open(f"{prefix}/revision/{rev}?blobs=true", 10) as r:
            info = json.load(r)
        if info["sha"] != rev:
            raise UpstreamError("HF_REVISION_" + alias)
        files = {}
        base = work / "assets" / k / rev
        for f in info["siblings"]:
            name = f["rfilename"]
            tensor = bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name))
            if (
                not tensor
                and name != INDEX
                and name not in PROCESSORS
                and name not in ref["files"]
            ):
                continue
            remote = (f.get("lfs") or {}).get("sha256")
            expected = ref["files"].get(name, remote)
            if (
                (remote and remote != expected)
                or (tensor and not remote)
                or (expected and not re.fullmatch("[0-9a-f]{64}", expected))
                or (not expected and not re.fullmatch("[0-9a-f]{40}", f.get("blobId", "")))
                or type(f["size"]) is not int
                or f["size"] <= 0
                or name in files
            ):
                raise UpstreamError("HF_INTEGRITY_" + alias)
            files[name] = _File(
                f"{HUB}/{repo}/resolve/{rev}/{name}",
                base / name,
                f["size"],
                expected,
                f.get("blobId"),
            )
        tensors = [x for x in files if x.endswith(".safetensors")]
        if (
            not ref["files"].keys() <= files.keys()
            or not tensors
            or (INDEX not in files and tensors != ["model.safetensors"])
        ):
            raise UpstreamError("HF_INCOMPLETE_" + alias)
        return files
    except UpstreamError:
        raise
    except Exception:
        raise UpstreamError("HF_METADATA_" + alias) from None


def _prepare(work):
    refs = pins()
    with ThreadPoolExecutor(max_workers=8) as pool:
        inventory = dict(
            zip(refs, pool.map(lambda k: _inventory(work, k, refs[k]), refs), strict=True)
        )
    archive = _File(ncbi.URL, ncbi_path(work), ARCHIVE_BYTES, ncbi.SHA256[ncbi.SNAPSHOT])
    needed = 0
    for entry in [archive, *(f for group in inventory.values() for f in group.values())]:
        if entry.path.resolve() != entry.path or entry.partial.is_symlink():
            raise UpstreamError("ASSET_SYMLINK")
        prior = entry.path if entry.path.is_file() else entry.partial
        received = prior.stat().st_size if prior.is_file() else 0
        needed += entry.size - min(entry.size, received)
    free = shutil.disk_usage(work).free
    if free < needed + RESERVE:
        raise UpstreamError("DISK_SPACE")
    return (
        refs,
        inventory,
        archive,
        {"free_bytes": free, "download_bytes": needed, "reserve_bytes": RESERVE},
    )


def preflight(work, *, local=False):
    """No weights or study inputs are read. Hub traffic consists of metadata only."""
    hw = _runtime()
    if local:
        # The controller verifies the completed, hash-bound registry separately.
        # Recheck the new allocation without needing Hub credentials or connectivity.
        refs = pins()
        free = shutil.disk_usage(work).free
        if free < 16 * 2**30:
            raise UpstreamError("DISK_SPACE")
        storage = dict(free_bytes=free, download_bytes=0, reserve_bytes=16 * 2**30)
    else:
        refs, _, _, storage = _prepare(work)
    return dict(
        **hw,
        **storage,
        hub_access={} if local else dict.fromkeys(refs, True),
        hub_auth="local" if local else ("token" if _hub_token() else "anonymous"),
        revisions={k: v["revision"] for k, v in refs.items()},
    )


def _transfer(entry, pos):
    with _open(entry.url, 90, pos) as r:
        if (
            r.status == 206
            and r.headers.get("Content-Range") == f"bytes {pos}-{entry.size-1}/{entry.size}"
        ):
            mode = "ab"
        elif r.status == 200:  # origin ignores Range
            mode = "wb"
        else:
            raise UpstreamError("ASSET_RANGE")
        with entry.partial.open(mode) as out:
            shutil.copyfileobj(r, out, 2**20)
            out.flush()
            os.fsync(out.fileno())


def _fetch(entry):
    """Resume from bytes on disk after a disconnect. Verify before atomic publication."""
    dst, tmp = entry.path, entry.partial
    dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not dst.exists():
        if tmp.exists() and tmp.stat().st_size > entry.size:
            tmp.unlink()
        transient = (TimeoutError, ConnectionError, IncompleteRead, ssl.SSLEOFError, socket.gaierror)
        for attempt in range(4):
            pos = tmp.stat().st_size if tmp.exists() else 0
            if pos >= entry.size:
                break
            try:
                _transfer(entry, pos)
            except HTTPError:
                raise
            except (URLError, *transient) as exc:
                if isinstance(exc, URLError) and not isinstance(exc.reason, transient):
                    raise
                if attempt == 3:
                    raise UpstreamError("ASSET_NETWORK") from None
            else:
                # A bounded HTTP read can end early without raising IncompleteRead.
                if tmp.stat().st_size >= entry.size or attempt == 3:
                    break
            time.sleep(2**attempt)
    path = dst if dst.exists() else tmp
    if path.stat().st_size != entry.size:
        raise UpstreamError("ASSET_SIZE")
    sha = workflow.file_hash(path)
    if entry.sha256:
        ok = sha == entry.sha256
    else:
        # The Hub represents small, non-LFS JSON metadata by Git blob ID.
        blob = b"blob %d\0" % entry.size + path.read_bytes()
        ok = hashlib.sha1(blob, usedforsecurity=False).hexdigest() == entry.git
    if not ok:
        if path == tmp:
            tmp.unlink()
        raise UpstreamError("ASSET_CHECKSUM")
    if path == tmp:
        os.replace(tmp, dst)
    return sha


def _model(k, ref, files):
    base = files["config.json"].path.parent
    shards = {n for n in files if n.endswith(".safetensors")}
    hashes = {n: _fetch(f) for n, f in files.items() if n not in shards}
    if INDEX in files and set(workflow.load(base / INDEX)["weight_map"].values()) != shards:
        raise UpstreamError("HF_WEIGHT_MAP_" + k.upper())
    workflow.verify_architecture(k, workflow.load(base / "config.json"))
    names = sorted(shards)
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes.update(zip(names, pool.map(lambda n: _fetch(files[n]), names), strict=True))
    if {p.name for p in base.iterdir() if not p.name.startswith(".")} != files.keys():
        raise UpstreamError("HF_UNEXPECTED_ASSET_" + k.upper())
    return dict(
        repo=ref["repo"],
        revision=ref["revision"],
        path=str(base),
        sha256=digest(hashes),
        license=f'{HUB}/{ref["repo"]}/blob/{ref["revision"]}/README.md',
        width=16 if k == "granite8" else 8,
    )


def download(work):
    """Check repository access and disk headroom before the first large file."""
    refs, inventory, archive, _ = _prepare(work)
    try:
        _fetch(archive)
    except Exception:
        raise UpstreamError("NCBI_SNAPSHOT") from None
    registry = {}
    for k, ref in refs.items():
        try:
            registry[k] = _model(k, ref, inventory[k])
        except UpstreamError:
            raise
        except Exception:
            raise UpstreamError("HF_DOWNLOAD_" + k.upper()) from None
    return registry
