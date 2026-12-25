"""Local, token-in/token-out generation and restartable request accounting."""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

from ci_rasp.rq3.prompts import canonical
from ci_rasp.rq3.prompts import digest as sha

from .models import OUTPUT_CAP, SETTINGS, messages, parse


def distribute(rows, replicas):
    """Never split the two halves of a timed pair across processes."""
    result = [[] for _ in range(replicas)]
    index = 0
    for r in rows:
        if r["panel"] == "extra":
            slot = (r["batch"] - 1) % replicas
        else:
            slot = index % replicas
            index += 1
        result[slot].append(r)
    return result


def units(rows, width):
    if width < 1:
        raise ValueError("Invalid concurrency")
    paired = defaultdict(list)
    pending = []
    for r in rows:
        if r["panel"] == "extra":
            paired[r["batch"]].append(r)
        else:
            pending.append(r)
            if len(pending) == width:
                yield pending
                pending = []
    if pending:
        yield pending
    for group in paired.values():
        first = group[0]["first"]
        for fmt in (first, "H" if first == "A" else "A"):
            yield [r for r in group if r["fmt"] == fmt]


class IntegrityError(ValueError):
    """A request and its receipt cannot be identified as the same item."""


class RetryRequest(Exception):
    """A failed engine request with no score to record."""


def output(tokenizer, r, reply, stop_ids):
    if len(reply.outputs) != 1:
        raise RetryRequest("completion_count")
    c = reply.outputs[0]
    if c.finish_reason in ("error", "abort") and not reply.prompt_token_ids:
        raise RetryRequest(c.finish_reason)
    if (
        not reply.prompt_token_ids
        or len(reply.prompt_token_ids) != r["L"]
        or sha(list(reply.prompt_token_ids)) != r["ids_sha256"]
    ):
        raise IntegrityError("Engine prompt token mismatch")
    if c.finish_reason in ("error", "abort"):
        raise RetryRequest(c.finish_reason)
    if c.finish_reason not in ("stop", "length", "repetition"):
        raise RetryRequest("unknown_finish")
    # Repetition is an observed invalid completion. Count its generated tokens.
    o = parse(SETTINGS[r["setting"]], tokenizer, c.token_ids, c.finish_reason, stop_ids)
    metrics = getattr(reply, "metrics", None)

    def since_start(name):
        t = getattr(metrics, name, None)
        start = getattr(metrics, "arrival_time", None)
        return t - start if t is not None and start is not None and t >= start else None

    # vLLM reports frontend arrival in wall time and core token times on a separate clock.
    ttft = getattr(metrics, "first_token_latency", None)
    duration = since_start("finished_time")
    source = "engine"
    if ttft is None:
        ttft = since_start("first_token_time")
    if duration is None:
        first, last = (getattr(metrics, k, None) for k in ("first_token_ts", "last_token_ts"))
        if None not in (ttft, first, last) and 0 < first <= last:
            duration = ttft + (last - first)
            source = "ttft_plus_decode"
    if duration is None:
        source = "unavailable"
    return dict(
        o,
        I=r["L"],
        U=r["L"] + o["O"],
        missing=False,
        ttft=ttft,
        latency=duration,
        timing_source=source,
    )


def _missing(r):
    return dict(
        I=r["L"],
        T=None,
        U=None,
        O=None,
        ttft=None,
        seconds=None,
        latency=None,
        amortized_seconds=None,
        peak_gb=None,
        label=None,
        invalid=False,
        truncated=False,
        missing=True,
        finish="technical",
        channel="missing",
        device_seconds=None,
    )


def _read(files, expected):
    attempts = defaultdict(int)
    done = {}
    charges = defaultdict(float)
    unmeasured = set()
    for file in files:
        with open(file, encoding="utf8") as log:
            for line in log:
                entry = json.loads(line)
                signature = entry.pop("sha256")
                k = entry["id"]
                if (
                    k not in expected
                    or k in done
                    or sha(entry) != signature
                    or entry["request"] != expected[k]
                ):
                    raise ValueError("Invalid, duplicate or unrelated receipt")
                attempts[k] += 1
                if entry["wall"] is None:
                    unmeasured.add(k)
                else:
                    charges[k] += entry["wall"] / entry["batch_size"]
                if entry["attempt"] != attempts[k] or attempts[k] > 3:
                    raise ValueError("Retry sequence mismatch")
                if entry["result"] is not None or attempts[k] == 3:
                    done[k] = entry["result"]
    return attempts, done, charges, unmeasured


def _expected(rows):
    expect = {r["id"]: sha(r) for r in rows}
    if len(expect) != len(rows):
        raise ValueError("Duplicate request")
    return expect


def collect(rows, files):
    """Score only after every expected request has a terminal record."""
    expected = _expected(rows)
    if any(Path(f).with_suffix(".invalid").exists() for f in files):
        raise IntegrityError("Shard has a failed identity check")
    attempts, done, charges, unmeasured = _read(files, expected)
    if set(done) != set(expected):
        raise ValueError("Incomplete request set")
    scored = []
    for r in rows:
        receipt = done[r["id"]] or _missing(r)
        correct = None if receipt["missing"] else int(receipt["label"] == r["answer"])
        scored.append(
            dict(
                r,
                **receipt,
                correct=correct,
                attempts=attempts[r["id"]],
                all_attempt_seconds=charges[r["id"]],
                timing_complete=r["id"] not in unmeasured,
            )
        )
    return scored


def execute(rows, file, pipe, *, width, pause=None):
    """One writer per shard. A killed writer may leave one uncommitted final line."""
    file = Path(file)
    expected = _expected(rows)
    import fcntl

    with file.open("a+b") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if log.tell():
            log.seek(-1, 2)
            if log.read(1) != b"\n":
                log.seek(0)
                log.truncate(log.read().rfind(b"\n") + 1)
                log.seek(0, 2)
        journal = file.with_suffix(".pending")
        fatal = file.with_suffix(".invalid")
        if fatal.exists():
            raise IntegrityError("Prompt or receipt integrity failure on previous invocation")

        def append(record):
            log.write((canonical(dict(record, sha256=sha(record))) + "\n").encode())
            log.flush()

        try:
            attempts, done, _, _ = _read([file], expected)
            if journal.exists():
                # A crash may have happened after any individual result was saved.
                for entry in json.loads(journal.read_text()):
                    k = entry["id"]
                    if entry["request"] != expected[k] or entry["attempt"] not in (
                        attempts[k],
                        attempts[k] + 1,
                    ):
                        raise IntegrityError("Unrelated interrupted request")
                    if k not in done and entry["attempt"] == attempts[k] + 1:
                        append(
                            dict(entry, wall=None, session=None, error="Interrupted", result=None)
                        )
                os.fsync(log.fileno())
                attempts, done, _, _ = _read([file], expected)
                journal.unlink()
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            fatal.touch()
            raise IntegrityError("Corrupt request journal or receipt chain") from exc

        for group in units(rows, width):
            active = [r for r in group if r["id"] not in done]
            # Keep both matched H4 calls on this engine. Never pause between
            # retries or leave an in-flight journal for a planned handover.
            head = group[0]
            if active and pause and (head["panel"] != "extra" or head["fmt"] == head["first"]):
                if pause():
                    return False
            clean = len(active) == len(group) and all(not attempts[r["id"]] for r in active)
            while active:
                inflight = [
                    dict(
                        id=r["id"],
                        request=expected[r["id"]],
                        attempt=attempts[r["id"]] + 1,
                        batch_size=len(active),
                    )
                    for r in active
                ]
                from .workflow import save

                save(journal, inflight)
                start = time.monotonic()
                retry = []
                try:
                    try:
                        replies = pipe(active)
                        elapsed = getattr(pipe, "generate_seconds", time.monotonic() - start)
                        if len(replies) != len(active):
                            raise IntegrityError("Batch outputs cannot be mapped to requests")
                        error = None
                    except (TimeoutError, ConnectionError, OSError) as exc:
                        replies = [None] * len(active)
                        elapsed = time.monotonic() - start
                        error = type(exc).__name__
                    for r, request, reply in zip(active, inflight, replies, strict=True):
                        outcome, reason = None, error
                        if error is None:
                            try:
                                if reply is None:
                                    raise RetryRequest("empty_reply")
                                outcome = output(pipe.tokenizer, r, reply, pipe.stop_ids)
                            except RetryRequest as exc:
                                reason = str(exc)
                        session = getattr(pipe, "session", None)
                        if outcome is not None:
                            # Request latency, batch throughput and TP device cost are separate.
                            outcome.update(
                                session=session,
                                batch_seconds=elapsed,
                                batch_size=len(active),
                                seconds=elapsed / len(active),
                                amortized_seconds=elapsed / len(active),
                                device_seconds=(
                                    elapsed * SETTINGS[r["setting"]].tp if clean else None
                                ),
                                peak_gb=getattr(pipe, "peak_gb", None),
                            )
                        append(
                            dict(
                                request,
                                wall=elapsed,
                                error=reason,
                                result=outcome,
                                session=session,
                            )
                        )
                        attempts[r["id"]] += 1
                        if outcome is None and attempts[r["id"]] < 3:
                            retry.append(r)
                except IntegrityError:
                    fatal.touch()
                    raise
                os.fsync(log.fileno())
                journal.unlink()
                active = retry
                clean = False


class LocalEngine:
    """Optional vLLM backend. Construct only inside an authorized GPU worker."""

    def __init__(self, setting, tokenizer, path, cap, width, context):
        import uuid

        from vllm import LLM, SamplingParams

        self.session = uuid.uuid4().hex
        self.cls = SamplingParams
        self.setting = setting
        self.tokenizer = tokenizer
        self.cap = cap
        self.context = context
        if type(width) is not int or width < 1 or context <= cap:
            raise ValueError("Invalid engine concurrency or context")
        self.peak_gb = None
        gen = Path(path) / "generation_config.json"
        config = json.loads((Path(path) / "config.json").read_text())
        generation = json.loads(gen.read_text()) if gen.is_file() else {}
        # Zero is a valid stop ID. Never fall back just because the ID is falsy.
        sources = (generation, config, config.get("text_config") or {})
        eos = next(
            (z["eos_token_id"] for z in sources if z.get("eos_token_id") is not None),
            tokenizer.eos_token_id,
        )
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        if tokenizer.eos_token_id is not None:
            self.stop_ids.add(tokenizer.eos_token_id)
        if not self.stop_ids or not all(type(i) is int for i in self.stop_ids):
            raise ValueError("Missing model EOS ids")
        self.text_only = config.get("vision_config") is not None
        self.llm = LLM(
            model=str(path),
            tokenizer=str(path),
            trust_remote_code=False,
            tensor_parallel_size=setting.tp,
            dtype="bfloat16",
            generation_config="vllm",
            max_model_len=context,
            max_num_seqs=width,
            enable_prefix_caching=False,
            seed=0,
            disable_log_stats=False,
            **({"language_model_only": True} if self.text_only else {}),
        )
        # Check the post-initialization limit, including any backend auto-fit.
        # Cache block counts alone do not imply a token capacity for hybrid models.
        backend = getattr(self.llm, "llm_engine", None)
        runtime = getattr(backend, "vllm_config", None)
        for source in (self.llm, backend, runtime):
            limit = getattr(getattr(source, "model_config", None), "max_model_len", None)
            if limit is not None and limit < context:
                raise IntegrityError("Engine reduced the reserved context")
        active = getattr(getattr(runtime, "scheduler_config", None), "max_num_seqs", None)
        if active is not None and active != width:
            raise IntegrityError("Engine changed the requested concurrency")

    def __call__(self, rows):
        from .tokens import encode

        prompts = []
        params = []
        for r in rows:
            if r["panel"] != "synthetic" and self.cap != OUTPUT_CAP:
                raise IntegrityError("Unexpected study output budget")
            if r["L"] + self.cap > self.context:
                raise IntegrityError("Prompt leaves insufficient context for output")
            msg, body = messages(r)
            ids, _ = encode(self.tokenizer, msg, body, r, self.setting.template, match_only=True)
            if len(ids) != r["L"] or sha(list(ids)) != r["ids_sha256"]:
                raise IntegrityError("Tokenizer changed after audit")
            prompts.append({"prompt_token_ids": list(ids)})
            params.append(
                self.cls(
                    **self.setting.params(r["seed"], self.cap),
                    stop_token_ids=sorted(self.stop_ids),
                )
            )
        self.monitor.reset()
        start = time.monotonic()
        outputs = self.llm.generate(prompts, sampling_params=params, use_tqdm=False)
        self.generate_seconds = time.monotonic() - start
        self.monitor._sample()
        self.peak_gb = self.monitor.peak
        for reply in outputs:
            if reply is not None and len(reply.outputs) == 1:
                c = reply.outputs[0]
                if c.finish_reason not in ("error", "abort") and (
                    len(c.token_ids) > self.cap
                    or (c.finish_reason == "length" and len(c.token_ids) != self.cap)
                ):
                    raise IntegrityError("Engine output violates the token budget")
        return outputs
