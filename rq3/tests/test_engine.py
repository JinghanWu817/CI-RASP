from types import SimpleNamespace

import pytest

from rq3.engine import collect, distribute, execute, output, sha, units


class Toy:
    def decode(self, ids, **kwargs):
        return "".join(["<eos>", "Yes", "No", "secret", "</think>"][i] for i in ids)


def request(i=0, **kw):
    r = dict(
        id=f"r{i}",
        setting="granite8-on",
        panel="natural",
        block="X",
        batch=0,
        fmt="MD",
        L=3,
        ids_sha256=sha([1, 3, 9]),
        seed=220,
        answer="Yes",
    )
    return dict(r, **kw)


def receipt(ids=[1, 3, 9]):
    return SimpleNamespace(
        prompt_token_ids=ids,
        outputs=[SimpleNamespace(token_ids=[3, 4, 1, 0], finish_reason="stop")],
        metrics=None,
    )


def test_mismatch_never_scores():
    r = request()
    with pytest.raises(ValueError):
        output(Toy(), r, receipt([1, 9, 3]), {0})
    o = output(Toy(), r, receipt(), {0})
    assert o["T"] == 1 and o["I"] == 3 and o["O"] == 4 and o["U"] == 7
    assert "secret" not in str(o) and "answer" not in o and o["label"] == "Yes"


class Pipe:
    tokenizer = Toy()
    stop_ids = {0}

    def __init__(self, fail):
        self.fail = fail

    def __call__(self, items):
        if self.fail:
            self.fail -= 1
            raise TimeoutError("secret")
        return [receipt() for _ in items]


def test_timing_handles_different_clocks():
    reply = receipt()
    reply.metrics = SimpleNamespace(
        arrival_time=1760790123.0,
        first_token_ts=1024.0,
        last_token_ts=1024.25,
        first_token_latency=0.08,
    )
    o = output(Toy(), request(), reply, {0})
    assert o["ttft"] == 0.08 and o["latency"] == pytest.approx(0.33)
    assert o["timing_source"] == "ttft_plus_decode"


def test_retry_resume_and_tamper(tmp_path):
    rows = [request(i) for i in range(5)]
    file = tmp_path / "a.jsonl"
    execute(rows, file, Pipe(1), width=2)
    first = file.read_bytes()
    assert "secret" not in first.decode()
    assert len(first.splitlines()) == 7
    execute(rows, file, Pipe(99), width=2)
    assert first == file.read_bytes()
    scored = collect(rows, [file])
    assert sum(x["correct"] for x in scored) == 5
    assert "session" in scored[0]
    with pytest.raises(ValueError):
        collect(rows + [request(8)], [file])
    with pytest.raises(ValueError):
        collect([dict(r, seed=0) for r in rows], [file])
    file.write_bytes(first.replace(b'"Yes"', b'"No"'))
    with pytest.raises(ValueError):
        collect(rows, [file])


def test_abrupt_interrupt_costs_an_attempt(tmp_path):
    class Crash:
        def __call__(self, rows):
            raise KeyboardInterrupt()

    file = tmp_path / "worker.jsonl"
    with pytest.raises(KeyboardInterrupt):
        execute([request()], file, Crash(), width=1)
    execute([request()], file, Pipe(2), width=1)
    assert collect([request()], [file])[0]["missing"]


def test_terminal_missing_is_not_zero(tmp_path):
    file = tmp_path / "a.jsonl"
    execute([request()], file, Pipe(20), width=3)
    assert len(file.read_text().splitlines()) == 3
    r = collect([request()], [file])[0]
    assert r["missing"] and r["T"] is None and r["O"] is None and r["correct"] is None


def test_balance_pairs():
    rows = [
        request(
            i,
            panel="extra",
            batch=i // 8 + 1,
            first="H" if i < 8 else "A",
            fmt="A" if i % 2 else "H",
        )
        for i in range(16)
    ]
    split = distribute(rows, 2)
    assert sorted(map(len, split)) == [8, 8]
    for part in split:
        assert len({r["batch"] for r in part}) == 1
        chunks = list(units(part, 2))
        assert len(chunks) == 2 and chunks[0][0]["fmt"] == part[0]["first"]
        assert [[x["id"] for x in block] for block in chunks] == [
            [x["id"] for x in part if x["fmt"] == fmt]
            for fmt in (part[0]["first"], "H" if part[0]["first"] == "A" else "A")
        ]
