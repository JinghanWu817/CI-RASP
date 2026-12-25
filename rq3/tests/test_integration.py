"""Exercise the full adapter contract on one synthetic tree, without weight files."""

import json
import sys
from types import SimpleNamespace

from rq3 import tokens
from rq3.controller import make_report
from rq3.engine import LocalEngine, collect, execute
from rq3.models import CHECKPOINTS, OUTPUT_CAP, SETTINGS
from rq3.panels import generate
from rq3.tests.test_tokens import FakeTokenizer
from rq3.workflow import Audit, read_rows, write_rows


class TextCodec(FakeTokenizer):
    eos_token_id = 0

    def decode(self, ids, **kwargs):
        words = ["<eos>", "Yes", "scratch", "</think>", "<|channel>thought\n", "<channel|>"]
        return "".join(words[i] for i in ids)


class Backend:
    """The engine receives only token IDs. Return a known channel and answer."""

    def __init__(self, model, **options):
        self.key = model.split("/")[-1]

    def generate(self, prompts, sampling_params, use_tqdm):
        out = []
        for x, s in zip(prompts, sampling_params, strict=True):
            if set(x) != {"prompt_token_ids"} or s.n != 1:
                raise ValueError("External evidence in a request")
            header = (
                []
                if not self.key.endswith("-on")
                else ([4, 2, 5] if self.key.startswith("gemma") else [2, 3])
            )
            completion = SimpleNamespace(token_ids=header + [1, 0], finish_reason="stop")
            out.append(
                SimpleNamespace(outputs=[completion], prompt_token_ids=x["prompt_token_ids"])
            )
        return out


def test_eleven_modes_to_reports(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Backend, SamplingParams=SimpleNamespace)
    )
    # Shorten the reference dictionary only in this synthetic fixture.
    monkeypatch.setattr(tokens, "NAMES", tokens.NAMES[:10])
    codecs = {k: TextCodec(gemma=k.startswith("gemma")) for k in CHECKPOINTS}
    items = generate(71, False, set(), small=True)
    rows = Audit(codecs).block([next(items) for _ in range(32)], SETTINGS.values())
    write_rows(tmp_path / "prompts", rows)
    rows = list(read_rows(tmp_path / "prompts"))
    joined = []
    for s in SETTINGS.values():
        root = tmp_path / s.name
        root.mkdir()
        (root / "config.json").write_text('{"eos_token_id":0}')
        pipe = LocalEngine(s, codecs[s.key], root, OUTPUT_CAP, 8, OUTPUT_CAP + 4096)
        pipe.monitor = SimpleNamespace(reset=lambda: None, _sample=lambda: None, peak=1.0)
        part = [r for r in rows if r["setting"] == s.name]
        file = root / "receipts"
        execute(part, file, pipe, width=8)
        scored = collect(part, [file])
        assert sum(r["correct"] for r in scored) == 16
        assert all(r["T"] == (1 if s.on else None) for r in scored)
        assert "scratch" not in file.read_text()
        joined.extend(scored)
    make_report(tmp_path, joined, draws=20)
    report = json.loads((tmp_path / "results.json").read_text())
    assert set(report["settings"]) == set(SETTINGS)
    assert report["H1_coverage"]["complete"] == 0
    assert report["replication"]["H1"]["both"] is None
    assert "architecture" in report
    assert "H4" in (tmp_path / "summary.md").read_text()
    assert "G(T)" in (tmp_path / "summary.md").read_text()
    assert "J_H" in (tmp_path / "summary.md").read_text()


def test_six_questions_hides_only_one_slot():
    from rq3.token_sets import _six_questions

    one = []
    for source, target, answer in [
        (0, 0, "Yes"),
        (0, 1, "No"),
        (1, 1, "Yes"),
        (1, 2, "No"),
        (2, 2, "Yes"),
        (2, 0, "No"),
    ]:
        one.append(
            dict(
                src=source,
                dst=target,
                answer=answer,
                i_question=2,
                q_s=[2, 3],
                q_t=[4, 5],
                _ids=[7, 7, source, 11, target, 3],
            )
        )
    assert _six_questions(one)
    one[0]["_ids"].append(99)
    assert not _six_questions(one)
