"""Opt-in loopback-only OpenAI chat transport and durable receipts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import sqlite3
import time

from .prompts import canonical, digest


def validate_setting(setting):
    allowed = {
        "model",
        "mode",
        "revision",
        "tokenizer_revision",
        "template_sha256",
        "template_verified",
        "max_tokens",
        "temperature",
        "extra_body",
        "run_id",
        "release",
    }
    if set(setting) - allowed:
        raise ValueError("Unexpected setting fields")
    for name in ("model", "mode", "revision", "tokenizer_revision", "template_sha256"):
        if not isinstance(setting.get(name), str) or not setting[name].strip():
            raise ValueError("Unpinned inference setting: " + name)
    try:
        if len(bytes.fromhex(setting["template_sha256"])) != 32:
            raise ValueError
    except ValueError:
        raise ValueError("Invalid template digest") from None
    if setting.get("template_verified") is not True:
        raise ValueError("Calibrate and verify chat mode before evaluation")
    if setting["mode"] not in ("on", "off", "medium", "standard"):
        raise ValueError("Unknown mode")
    extra = setting.get("extra_body", {})
    if not isinstance(extra, dict) or set(extra) - {
        "chat_template_kwargs",
        "reasoning_effort",
        "top_p",
        "top_k",
        "seed",
        "min_p",
    }:
        raise ValueError("Unsupported generation option")
    if setting.get("max_tokens") != 4096 or not 0 <= setting["temperature"] <= 2:
        raise ValueError("Invalid decoding settings")
    canonical(setting)


def chat(row, setting, port):
    """No proxy, redirects, authentication, automatic remote fallback or server discovery."""
    body = dict(
        model=setting["model"],
        messages=row["messages"],
        max_tokens=setting["max_tokens"],
        temperature=setting["temperature"],
        stream=False,
        **setting.get("extra_body", {}),
    )
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=600)) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=canonical(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local chat failed with HTTP {response.status}")
        raw = json.load(response)
    return raw


def receipt(raw, setting):
    """Persist the label, never raw generations or private reasoning text."""
    if raw.get("model") != setting["model"] or len(raw["choices"]) != 1:
        raise ValueError("Unexpected model ID or response count")
    choice = raw["choices"][0]
    message = choice["message"]
    text = message.get("content")
    parsed = None
    if isinstance(text, str) and not message.get("refusal") and choice["finish_reason"] == "stop":
        text = text.strip()
        if text in ("Yes", "No"):
            parsed = text
        elif text.startswith("["):
            try:
                ids = json.loads(text)
                if (
                    isinstance(ids, list)
                    and all(type(i) is int for i in ids)
                    and len(set(ids)) == len(ids)
                ):
                    parsed = sorted(ids)
            except (ValueError, RecursionError):
                pass
    u = raw["usage"]
    t = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    for n in (u["prompt_tokens"], u["completion_tokens"]):
        if type(n) is not int or n < 0:
            raise ValueError("Invalid usage totals")
    for v, n in ((t, u["completion_tokens"]), (cached, u["prompt_tokens"])):
        if v is not None and (type(v) is not int or not 0 <= v <= n):
            raise ValueError("Invalid usage detail")
    return dict(
        parsed=parsed,
        finish=choice["finish_reason"],
        input=u["prompt_tokens"],
        output=u["completion_tokens"],
        thinking=t,
        cached=cached,
        fingerprint=raw.get("system_fingerprint"),
    )


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("create table if not exists config(id integer primary key, value text not null)")
    db.execute("create table if not exists responses(id text primary key, value text not null)")
    db.execute("create table if not exists attempts(id text,status text,seconds real)")
    db.commit()
    return db


def collect(items, setting, path, port, concurrency, transport=chat):
    """Use one receipt DB per complete panel and setting. Rerun only missing IDs."""
    import fcntl

    validate_setting(setting)
    if not (1 <= port <= 65535 and 1 <= concurrency <= 128):
        raise ValueError("Invalid local port or concurrency")
    meta = dict(
        version=1,
        setting=setting,
        manifest=digest([i["id"] for i in items]),
        concurrency=concurrency,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock, closing(connect(path)) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with db:
            db.execute("insert or ignore into config values(1,?)", (canonical(meta),))
            if db.execute("select value from config where id=1").fetchone()[0] != canonical(meta):
                raise ValueError("Receipt cache belongs to different manifest or model settings")
        done = {k for k, in db.execute("select id from responses")}
        todo = [r for r in items if r["id"] not in done]

        def send(r):
            start = time.monotonic()
            try:
                val = receipt(transport(r, setting, port), setting)
                if type(val["parsed"]) is not type(r["answer"]):
                    val["parsed"] = None
                return val, "ok", time.monotonic() - start
            except Exception as error:
                return None, type(error).__name__, time.monotonic() - start

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for i in range(0, len(todo), concurrency):
                batch = todo[i : i + concurrency]
                start = time.monotonic()
                responses = list(pool.map(send, batch))
                batch_seconds = time.monotonic() - start
                failures = []
                with db:
                    for row, (val, status, seconds) in zip(batch, responses):
                        db.execute(
                            "insert into attempts values(?,?,?)", (row["id"], status, seconds)
                        )
                        if val is None:
                            failures.append(status)
                            continue
                        val.update(seconds=seconds, allocated_seconds=batch_seconds / len(batch))
                        db.execute(
                            "insert into responses values(?,?)", (row["id"], canonical(val))
                        )
                if failures:
                    raise RuntimeError(
                        "Batch incomplete. Check local service and resume. " + str(failures)
                    )
    return {"completed": len(items), "already_cached": len(done)}


def read_receipts(path, items):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        meta = json.loads(db.execute("select value from config where id=1").fetchone()[0])
        if meta.get("version") != 1 or meta["manifest"] != digest([r["id"] for r in items]):
            raise ValueError("Receipt manifest mismatch")
        receipts = {k: json.loads(v) for k, v in db.execute("select id,value from responses")}
        if set(receipts) != {r["id"] for r in items}:
            raise ValueError("Incomplete or extraneous receipts")
        meta["attempts"] = db.execute("select count(*) from attempts").fetchone()[0]
        return meta, receipts
