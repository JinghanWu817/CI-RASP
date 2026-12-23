"""Offline fixtures only. No credentials, Hub calls, weights or CUDA context."""

import hashlib
import io
import json
import sys
from types import SimpleNamespace as NS
from urllib.request import Request

import pytest

from rq3 import controller, ncbi, upstream as u, workflow


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Response(io.BytesIO):
    def __init__(self, data, offset=0):
        super().__init__(data[offset:])
        self.status = 206 if offset else 200
        self.headers = {"Content-Range": f"bytes {offset}-{len(data)-1}/{len(data)}"}


@pytest.fixture
def hub(monkeypatch):
    """Miniature Hub complete with eight repos, metadata, index files and signed hashes."""
    refs = u.pins()
    urls, calls = {}, []
    for k, ref in refs.items():
        rev, repo = ref["revision"], ref["repo"]
        index = json.dumps(
            {"weight_map": {"a": "model-a.safetensors", "b": "model-b.safetensors"}}
        ).encode()
        files = {"config.json": b"{}", "tokenizer.json": b"{}", "chat_template.jinja": b"prompt"}
        ref["files"] = {n: sha(b) for n, b in files.items()}
        files.update(
            {
                u.INDEX: index,
                "model-a.safetensors": b"WEIGHT-A",
                "model-b.safetensors": b"WEIGHT-B",
                "malware.py": b"never",
            }
        )
        siblings = []
        for name, b in files.items():
            urls[f"{u.HUB}/{repo}/resolve/{rev}/{name}"] = b
            desc = dict(rfilename=name, size=len(b))
            if name.endswith(".safetensors"):
                desc["lfs"] = {"sha256": sha(b)}
            else:
                desc["blobId"] = hashlib.sha1(
                    b"blob %d\0" % len(b) + b, usedforsecurity=False
                ).hexdigest()
            siblings.append(desc)
        api = f"{u.HUB}/api/models/{repo}"
        urls[f"{api}/revision/{rev}?blobs=true"] = json.dumps(
            dict(sha=rev, siblings=siblings)
        ).encode()
        urls[api + "/auth-check"] = b"{}"
    urls[ncbi.URL] = b"tiny fixture"

    def open_fixture(url, timeout, offset=0):
        calls.append((url, offset))
        return Response(urls[url], offset)

    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "fake-private")
    monkeypatch.setattr(u, "_open", open_fixture)
    monkeypatch.setattr(u, "pins", lambda: refs)
    monkeypatch.setattr(u, "ARCHIVE_BYTES", len(urls[ncbi.URL]))
    monkeypatch.setitem(ncbi.SHA256, ncbi.SNAPSHOT, sha(urls[ncbi.URL]))
    monkeypatch.setattr(
        u, "_runtime", lambda: dict(family="Ada", cuda="12.9", versions={"vllm": "0.20.0"})
    )
    monkeypatch.setattr(u.shutil, "disk_usage", lambda _: NS(free=600 * 10**9))
    monkeypatch.setattr(workflow, "verify_architecture", lambda *_: None)
    return urls, calls


def test_upstream_lock():
    refs = u.pins()
    assert {k: v["repo"] for k, v in refs.items()} == u.CHECKPOINTS
    assert len(refs) == 8
    assert len({v["revision"] for v in refs.values()}) == 8


def test_fast_check_resume_and_complete_registry(tmp_path, hub, monkeypatch):
    urls, calls = hub
    check = u.preflight(tmp_path)
    assert len(check["revisions"]) == 8 and check["hub_auth"] == "token"
    assert check["hub_access"] == dict.fromkeys(u.CHECKPOINTS, True)
    assert len(calls) == 16 and all("/api/models/" in url for url, _ in calls)
    assert "fake-private" not in json.dumps(check)
    ref = u.pins()["gemma26"]
    folder = tmp_path / "assets" / "gemma26" / ref["revision"]
    folder.mkdir(parents=True)
    (folder / ".model-a.safetensors.part").write_bytes(b"WEI")
    assert u.preflight(tmp_path)["download_bytes"] == check["download_bytes"] - 3
    reg = u.download(tmp_path)
    assert any(n == 3 and url.endswith("/model-a.safetensors") for url, n in calls)
    assert u.ncbi_path(tmp_path).read_bytes() == urls[ncbi.URL]
    assert not any(url.endswith(".py") for url, _ in calls)
    assert not list(tmp_path.rglob("*.part"))
    workflow.check_registry(json.loads(json.dumps(reg)))
    assert u.preflight(tmp_path)["download_bytes"] == 0
    calls.clear()
    monkeypatch.setattr(u.shutil, "disk_usage", lambda _: NS(free=u.RESERVE))
    assert reg == u.download(tmp_path)
    assert len(calls) == 16 and all("/api/models/" in url for url, _ in calls)
    (folder / "model-a.safetensors").write_bytes(b"tampered")
    with pytest.raises(u.UpstreamError, match="ASSET_CHECKSUM"):
        u.download(tmp_path)


@pytest.mark.parametrize(
    "case,code",
    [
        ("permission", "HF_ACCESS_EXAONE45"),
        ("anonymous_denied", "HF_ACCESS_GRANITE30"),
        ("revision", "HF_REVISION_GEMMA26"),
        ("storage", "DISK_SPACE"),
        ("missing_hash", "HF_INTEGRITY_GEMMA26"),
        ("symlink", "ASSET_SYMLINK"),
    ],
)
def test_pre_download_gate(tmp_path, hub, monkeypatch, case, code):
    urls, calls = hub
    if case == "permission":
        old = u._open

        def denied(url, *args):
            if url.endswith("/auth-check") and "EXAONE" in url:
                raise PermissionError("fake-private")
            return old(url, *args)

        monkeypatch.setattr(u, "_open", denied)
    elif case == "anonymous_denied":
        monkeypatch.delenv("HF_TOKEN")
        old = u._open

        def blocked(url, *args):
            if url.endswith("granite-4.2-30b/auth-check"):
                raise u.HTTPError(url, 403, "denied", {}, io.BytesIO())
            return old(url, *args)

        monkeypatch.setattr(u, "_open", blocked)
    elif case == "storage":
        monkeypatch.setattr(u.shutil, "disk_usage", lambda _: NS(free=u.RESERVE))
    elif case == "symlink":
        (tmp_path / "assets").symlink_to(tmp_path)
    else:
        address = next(x for x in urls if "26B" in x and "revision" in x)
        body = json.loads(urls[address])
        if case == "revision":
            body["sha"] = "1" * 40
        else:
            body["siblings"][-2].pop("lfs")
        urls[address] = json.dumps(body).encode()
    for process in (u.preflight, u.download):
        with pytest.raises(u.UpstreamError) as exc:
            process(tmp_path)
        assert exc.value.code == str(exc.value) == code
    assert all("/api/models/" in url for url, _ in calls)


def test_static_ncbi_hash_and_failed_partial(tmp_path, hub):
    urls, calls = hub
    urls[ncbi.URL] = b"fake content"
    with pytest.raises(u.UpstreamError, match="NCBI_SNAPSHOT"):
        u.download(tmp_path)
    assert not u.ncbi_path(tmp_path).exists()
    assert not any("/resolve/" in url for url, _ in calls)


def test_redirect_keeps_bearer_private():
    req = Request(u.HUB + "/resolve")
    req.add_unredirected_header("Authorization", "Bearer fake-private")
    r = u._SecureRedirect()
    same = r.redirect_request(req, None, 302, None, {}, u.HUB + "/api")
    cdn = r.redirect_request(same, None, 302, None, {}, "https://cdn.example/path")
    assert same.get_header("Authorization") == "Bearer fake-private"
    assert not cdn.has_header("Authorization")
    with pytest.raises(u.UpstreamError, match="INSECURE"):
        r.redirect_request(req, None, 302, None, {}, "http://cdn.example/")


def test_nvml_cuda_and_actual_engine_signature(monkeypatch):
    ids = [f"GPU-{i}" for i in range(4)]
    nv = NS(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetUUID=lambda x: x.encode(),
        nvmlDeviceGetHandleByUUID=lambda x: x,
        nvmlSystemGetDriverVersion=lambda: b"test",
    )

    class LLM:
        def __init__(self, **kwargs):
            raise AssertionError("preflight cannot load any weights")

    api = NS(EngineArgs=lambda language_model_only=False: None)
    hw = dict(family="A6000", cuda="12.9")
    monkeypatch.setattr(workflow, "versions", lambda: dict(vllm="0.21.0.dev0"))
    monkeypatch.setattr(controller, "_hardware", lambda: (hw, ids))
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=LLM))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", api)
    check = u._runtime()
    assert check["uuids"] == ids and check["language_model_only"] is True
    api.EngineArgs = lambda **kwargs: None
    with pytest.raises(u.UpstreamError, match="LANGUAGE_MODEL_ONLY"):
        u._runtime()
    hw["cuda"] = None
    with pytest.raises(u.UpstreamError, match="CUDA_VLLM_VERSION"):
        u._runtime()
    nv.nvmlDeviceGetUUID = lambda x: "GPU-9"
    with pytest.raises(u.UpstreamError, match="UUID_MISMATCH"):
        u._runtime()


def test_completed_assets_preflight_uses_no_network_or_token(tmp_path, hub, monkeypatch):
    _, calls = hub
    monkeypatch.delenv("HF_TOKEN")
    check = u.preflight(tmp_path, local=True)
    assert check["hub_auth"] == "local" and check["hub_access"] == {} and check["download_bytes"] == 0
    assert len(check["revisions"]) == 8
    monkeypatch.setattr(u.shutil, "disk_usage", lambda _: NS(free=0))
    with pytest.raises(u.UpstreamError, match="DISK_SPACE"):
        u.preflight(tmp_path, local=True)
    assert calls == []


@pytest.mark.parametrize(
    "status,code", [(401, "HF_ACCESS"), (403, "HF_ACCESS"), (429, "HF_NETWORK")]
)
def test_gated_http_response_has_no_implicit_grant_or_credential_leak(
    hub, tmp_path, monkeypatch, status, code
):
    _, calls = hub
    old = u._open

    def gate(url, *args):
        if url.endswith("gemma-4-26B-A4B-it/auth-check"):
            raise u.HTTPError(url, status, "fake-private", {}, io.BytesIO(b"fake-private"))
        return old(url, *args)

    monkeypatch.setattr(u, "_open", gate)
    with pytest.raises(u.UpstreamError) as exc:
        u.download(tmp_path)
    assert exc.value.code == str(exc.value) == code + "_GEMMA26"
    assert all("/api/models/" in url for url, _ in calls)


@pytest.mark.parametrize("blank", [None, "   "])
def test_anonymous_requests_omit_authorization_and_keep_ranges(monkeypatch, blank):
    seen = []
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if blank is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, blank)

    def send(req, timeout):
        seen.append((req.has_header("Authorization"), req.get_header("Range")))

    monkeypatch.setattr(u, "build_opener", lambda *_: NS(open=send))
    u._open(u.HUB + "/api/models/example/auth-check", 2)
    u._open(u.HUB + "/example/resolve/rev/weights", 2, 128)
    assert seen == [(False, None), (False, "bytes=128-")]


def test_auth_header_never_sent_to_ncbi(monkeypatch):
    seen = []

    def fake(req, timeout):
        seen.append((req.full_url, req.get_header("Authorization"), req.get_header("Range")))

    monkeypatch.setenv("HF_TOKEN", "synthetic")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "lower-priority")
    monkeypatch.setattr(u, "build_opener", lambda *_: NS(open=fake))
    u._open(ncbi.URL, 2)
    u._open(u.HUB + "/test", 2, 8)
    assert seen == [(ncbi.URL, None, None), (u.HUB + "/test", "Bearer synthetic", "bytes=8-")]


@pytest.mark.parametrize("responder", ["range", "restart", "wrong_range"])
def test_interrupted_shard_then_resume(tmp_path, hub, monkeypatch, responder):
    urls, calls = hub
    old = u._open
    target = next(url for url in urls if url.endswith("/model-b.safetensors"))
    data = urls[target]

    def truncated(url, timeout, offset=0):
        return Response(data[:4]) if url == target else old(url, timeout, offset)

    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(u, "_open", truncated)
    with pytest.raises(u.UpstreamError, match="ASSET_SIZE"):
        u.download(tmp_path)
    (partial,) = tmp_path.rglob("*.part")
    assert partial.read_bytes() == data[:4]
    dst = partial.with_name("model-b.safetensors")
    assert not dst.exists()

    def resume(url, timeout, offset=0):
        if url != target:
            return old(url, timeout, offset)
        assert offset == 4
        if responder == "restart":
            return Response(data)
        if responder == "wrong_range":
            return Response(data, 3)
        return Response(data, offset)

    monkeypatch.setattr(u, "_open", resume)
    calls.clear()
    if responder == "wrong_range":
        with pytest.raises(u.UpstreamError, match="ASSET_RANGE"):
            u.download(tmp_path)
        assert partial.read_bytes() == data[:4] and not dst.exists()
    else:
        workflow.check_registry(u.download(tmp_path))
        assert not partial.exists() and dst.read_bytes() == data
        assert not any(url == ncbi.URL for url, _ in calls)


def test_full_unpublished_part_verified_before_atomic_publish(tmp_path, hub):
    urls, calls = hub
    target = next(url for url in urls if url.endswith("/model-b.safetensors"))
    dst = tmp_path / "model-b.safetensors"
    data = urls[target]
    entry = u._File(target, dst, len(data), sha(data))
    entry.partial.write_bytes(b"Z" * len(data))
    with pytest.raises(u.UpstreamError, match="ASSET_CHECKSUM"):
        u._fetch(entry)
    assert not dst.exists() and not entry.partial.exists()
    entry.partial.write_bytes(data)
    assert u._fetch(entry) == sha(data)
    assert not calls and not entry.partial.exists() and dst.read_bytes() == data


def test_index_excludes_unlisted_shard_before_weights(tmp_path, hub):
    urls, calls = hub
    index = next(url for url in urls if url.endswith("/" + u.INDEX))
    metadata = next(url for url in urls if "/revision/" in url)
    body = json.loads(urls[metadata])
    index_row = next(x for x in body["siblings"] if x["rfilename"] == u.INDEX)
    data = json.dumps({"weight_map": {"a": "model-a.safetensors"}}).encode()
    index_row.update(
        size=len(data),
        blobId=hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest(),
    )
    urls[index] = data
    urls[metadata] = json.dumps(body).encode()
    with pytest.raises(u.UpstreamError, match="HF_WEIGHT_MAP_"):
        u.download(tmp_path)
    assert all(not url.endswith(".safetensors") for url, _ in calls)


def test_fetch_retries_interrupted_reads_with_the_actual_byte_range(tmp_path, monkeypatch):
    from urllib.error import URLError

    data = b"abcdefghij"
    entry = u._File(u.HUB + "/test", tmp_path / "weights", len(data), sha(data))
    seen, delays = [], []
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "fallback")
    monkeypatch.setattr("time.sleep", delays.append)

    class Reset(Response):
        def read(self, n):
            if self.tell():
                raise ConnectionResetError()
            return super().read(3)

    def send(req, timeout):
        assert not entry.path.exists()
        seen.append((req.get_header("Range"), req.get_header("Authorization")))
        if len(seen) == 1:
            return Reset(data)
        if len(seen) == 2:
            raise URLError(TimeoutError())
        if len(seen) == 3:
            # Short EOF without a socket exception.
            r = Response(data, 3)
            r.truncate(2)
            return r
        return Response(data, 5)

    monkeypatch.setattr(u, "build_opener", lambda *_: NS(open=send))
    assert u._fetch(entry) == sha(data)
    assert entry.path.read_bytes() == data and not entry.partial.exists()
    assert seen == [(v, "Bearer fallback") for v in (None, "bytes=3-", "bytes=3-", "bytes=5-")]
    assert delays == [1, 2, 4]


def test_fetch_retry_limit_preserves_partial(tmp_path, monkeypatch):
    entry = u._File(u.HUB + "/test", tmp_path / "weights", 8, sha(b"abcdefgh"))
    entry.partial.write_bytes(b"abc")
    seen, delays = [], []

    def offline(url, timeout, offset):
        seen.append(offset)
        raise TimeoutError()

    monkeypatch.setattr(u, "_open", offline)
    monkeypatch.setattr("time.sleep", delays.append)
    with pytest.raises(u.UpstreamError, match="ASSET_NETWORK"):
        u._fetch(entry)
    assert delays == [1, 2, 4] and seen == [3] * 4
    assert not entry.path.exists() and entry.partial.read_bytes() == b"abc"


def test_fetch_denied_is_not_retried(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    entry = u._File(u.HUB + "/test", tmp_path / "weights", 8, sha(b"abcdefgh"))
    monkeypatch.setattr("time.sleep", lambda _: pytest.fail("Do not retry HTTP 403"))

    def denied(url, timeout, offset):
        raise HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(u, "_open", denied)
    with pytest.raises(HTTPError):
        u._fetch(entry)
    assert not entry.path.exists()
