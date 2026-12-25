"""Synthetic vLLM boundary, width selection and replay checks. No GPU or study inputs."""

import sys
from types import SimpleNamespace as NS

import pytest

from rq3 import engine, models, smoke
from rq3.tests.test_gates_new import UUIDS, fake_launch
from rq3.tests.test_integration import Backend, TextCodec


class Monitor:
    def __init__(self, devices):
        self.peak = 40.0
        self.cards = devices
        self.event = NS(set=lambda: None)
        self.nv = NS(nvmlDeviceGetMemoryInfo=lambda card: NS(total=48 * 2**30))

    def reset(self):
        pass

    def _sample(self):
        pass


@pytest.fixture
def simulated(monkeypatch, tmp_path):
    tok = TextCodec()
    tok.get_chat_template = lambda: "synthetic"
    monkeypatch.setattr(smoke, "local_tokenizer", lambda path: tok)
    monkeypatch.setattr(smoke, "configure_worker", lambda *a: None)
    monkeypatch.setattr(smoke, "PeakMemory", Monitor)
    monkeypatch.setattr(smoke, "_visible_uuids", lambda: UUIDS[:1])
    model = tmp_path / "granite8-off"
    model.mkdir()
    (model / "config.json").write_text('{"eos_token_id":0}')
    return NS(model=dict(path=str(model), width=16), tok=tok, setting=models.SETTINGS[model.name])


@pytest.mark.parametrize("fault", [None, "short_prompt", "short_output", "early_stop"])
def test_worker_reaches_boundary_outside_the_eight_regular_probes(
    simulated, monkeypatch, tmp_path, fault
):
    calls = []

    class LongBackend(Backend):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            assert kwargs["max_model_len"] == 34907
            assert kwargs["max_num_seqs"] == 16  # Not capped at the number of formats.

        def generate(self, prompts, sampling_params, use_tqdm):
            calls.append(len(prompts))
            if len(prompts) == 8:
                assert all(s.max_tokens == 128 and not s.ignore_eos for s in sampling_params)
                return super().generate(prompts, sampling_params, use_tqdm)
            ids = prompts[0]["prompt_token_ids"]
            assert len(ids) == 34899 and sampling_params[0].max_tokens == 8
            assert sampling_params[0].ignore_eos and not sampling_params[0].detokenize
            if fault == "short_prompt":
                ids.pop()
            c = NS(
                finish_reason="stop" if fault == "early_stop" else "length",
                token_ids=[0] * (7 if fault == "short_output" else 8),
            )
            return [NS(prompt_token_ids=ids, outputs=[c])]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=LongBackend, SamplingParams=NS))
    args = (tmp_path, simulated.setting.name, 0, UUIDS[:1], simulated.model)
    file = tmp_path / "granite8-off-0.json"
    if fault:
        with pytest.raises(engine.IntegrityError, match="boundary"):
            smoke._worker(*args)
        assert not file.exists()
        return
    smoke._worker(*args)
    assert calls == [1, 8]
    record = smoke.load(file)
    assert not list(smoke._problems(record, simulated.setting, 0, UUIDS[:1], 16))
    assert record["capacity_input"] + record["capacity_output"] == 34907
    assert record["n"] == record["verified_inputs"] == 8
    assert "prompt_token_ids" not in record and "token_ids" not in record


@pytest.mark.parametrize("fault", ["cap", "context", "autofit", "width", "clipping", None])
def test_study_engine_checks_actual_input_and_reserved_output(simulated, monkeypatch, fault):
    row = dict(smoke.fixture(simulated.setting, simulated.tok, 0)[0], panel="natural")
    limit = row["L"] + 32768
    calls = []

    class StudyBackend(Backend):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.llm_engine = NS(
                vllm_config=NS(
                    model_config=NS(max_model_len=limit - int(fault == "autofit")),
                    scheduler_config=NS(max_num_seqs=4 if fault == "width" else 2),
                )
            )

        def generate(self, prompts, sampling_params, use_tqdm):
            calls.append(sampling_params[0].max_tokens)
            replies = super().generate(prompts, sampling_params, use_tqdm)
            if fault == "clipping":
                replies[0].outputs[0].finish_reason = "length"
            return replies

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=StudyBackend, SamplingParams=NS))

    def run():
        pipe = engine.LocalEngine(
            simulated.setting,
            simulated.tok,
            simulated.model["path"],
            16384 if fault == "cap" else 32768,
            2,
            limit - int(fault == "context"),
        )
        pipe.monitor = Monitor([])
        pipe([row])

    if fault:
        with pytest.raises(engine.IntegrityError):
            run()
    else:
        run()
    assert calls == ([32768] if fault in (None, "clipping") else [])


def test_retry_oom_rechecks_both_modes_and_resumes_verified_grid(simulated, monkeypatch, tmp_path):
    work = tmp_path / "smoke"
    registry = {k: dict(simulated.model, sha256=smoke.sha(k), width=8) for k in models.CHECKPOINTS}
    monkeypatch.setattr(smoke, "check_registry", lambda r: None)
    monkeypatch.setattr(smoke, "_hardware", lambda: (dict(family="Ada"), UUIDS))
    monkeypatch.setattr(smoke, "versions", lambda: {})
    monkeypatch.setattr(smoke, "fingerprint", lambda: "fixture")
    tried = []

    def oom(**kwargs):
        assert kwargs["max_model_len"] == 34907
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=oom, SamplingParams=NS))

    def launch(commands, target):
        for command in commands:
            _, name, i, _, model = command
            tried.append((name, i, model["width"]))
            if name == "granite8-on" and i == 3 and model["width"] > 2:
                target(*command)
            else:
                fake_launch([command], target)

    monkeypatch.setattr(smoke, "_spawn", launch)
    report = smoke._run(work, registry, resume=True)
    assert report["decision"] == "PASS" and len(report["replicas"]) == 26
    assert report["effective_widths"] == {**report["widths"], "granite8": 2}
    assert registry["granite8"]["width"] == 8
    for name in ("granite8-off", "granite8-on"):
        for i in range(4):
            assert [w for s, j, w in tried if (s, j) == (name, i)] == [8, 4, 2]
            assert report["replicas"][f"{name}-{i}.json"]["engine_width"] == 2
    tried.clear()
    assert smoke._run(work, registry, resume=True) == report
    assert not tried
    report["effective_widths"]["granite8"] = 4
    assert smoke.decision(report)["decision"] == "REVIEW"


@pytest.mark.parametrize("width, message", [(1, "CUDA out of memory"), (8, "bad config")])
def test_single_sequence_or_unrelated_failure_stops(
    simulated, monkeypatch, tmp_path, width, message
):
    def fail(**kwargs):
        raise RuntimeError(message)

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=fail, SamplingParams=NS))
    with pytest.raises(RuntimeError, match=message):
        smoke._worker(
            tmp_path, simulated.setting.name, 0, UUIDS[:1], dict(simulated.model, width=width)
        )
    assert not (tmp_path / "granite8-off-0.json").exists()
