"""CPU checks for the automatic smoke gate and the tree-free calibration panel."""

from types import SimpleNamespace as NS

import pytest

from ci_rasp.formats import FORMATS
from rq3 import controller, models, smoke


UUIDS = [f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(1, 5)]


def _row(fmt, text="Yes", finish="stop"):
    tok = NS(decode=lambda *a, **kw: text)
    parsed = models.parse(models.SETTINGS["gemma26-off"], tok, [1], finish, {0})
    assert "cannot determine" not in repr(parsed)
    return dict(parsed, fmt=fmt, missing=False, I=80)


def _data(trees, prior):
    return {
        "gemma26-off": trees + prior,
        "gemma26-on": [dict(_row(f), T=0, channel="empty") for f in FORMATS],
    }


def test_prior_cannot_move_tree_parse_warnings():
    # Real 864 + 16 count. Five malformed answers per format still pass 95%.
    trees = [_row(f, "Yes." if i < 5 else "Yes") for f in FORMATS for i in range(108)]
    prior = [_row("prior", "I cannot determine the answer.")] * 15 + [_row("prior", "Yes.")]
    stats = controller.technical(trees + prior)
    assert stats["parse_rate"] < 0.95 < stats["tree"]["parse_rate"]
    assert stats["prior"]["parse_rate"] == 0
    assert stats["prior"]["refusal_rate"] == 15 / 16
    assert stats["prior"]["invalid"] == 16
    assert set(stats["by_format"]) == set(FORMATS)
    assert "low_tree_parse_rate" not in stats["warnings"]
    assert "refusal" in stats["warnings"]
    assert models.decision(_data(trees, prior), models.OUTPUT_CAP) == "PASS"
    # Four more malformed tree answers. Perfect priors cannot hide the tree warning.
    trees[5:9] = [_row(FORMATS[0], "Yes.")] * 4
    prior = [_row("prior")] * 16
    stats = controller.technical(trees + prior)
    assert stats["parse_rate"] == 0.95 > stats["tree"]["parse_rate"]
    assert "low_tree_parse_rate" in stats["warnings"]
    assert models.decision(_data(trees, prior), models.OUTPUT_CAP) == "PASS"
    malformed = [_row(f, "Yes.") for f in FORMATS]
    assert models.decision(_data(malformed, prior), models.OUTPUT_CAP) == "REVIEW"


def test_prior_missing_is_not_refusal_and_still_blocks():
    trees = [_row(f) for f in FORMATS]
    missing = dict(_row("prior", "I don't know."), missing=True)
    assert controller.technical(trees + [missing])["prior"]["refusals"] == 0
    assert models.decision(_data(trees, [missing]), models.OUTPUT_CAP) == "REVIEW"
    cut = dict(_row("prior", "", "length"), O=models.OUTPUT_CAP)
    assert models.decision(_data(trees, [cut]), models.OUTPUT_CAP) == "PASS"
    stats = controller.technical(trees + [cut])
    assert stats["prior"]["truncated_off"] == 1
    assert stats["tree"]["truncated"] == 0
    assert "truncated" in stats["warnings"]
    unexpected = dict(cut, channel="unexpected")
    assert models.decision(_data(trees, [unexpected]), models.OUTPUT_CAP) == "REVIEW"


def _replica(name, index, uuids, width=8):
    s = models.SETTINGS[name]
    result = dict(
        name=name,
        replica=index,
        uuid=uuids,
        n=8,
        verified_inputs=8,
        missing=0,
        channels={"counted": 5, "truncated_open": 3} if s.on else {"off": 8},
        missing_thought_count=0,
        cap=128,
        max_input=312,
        output_cap=32768,
        context=34907,
        engine_width=width,
        capacity_input=34899,
        capacity_output=8,
        capacity_seconds=1.0,
        capacity_peak_gib=37.8,
        load_peak_gib=37.2,
        peak_gb=37.5,
        total_gib=[47.5] * s.tp,
        load_seconds=25.5,
        batch_wall_seconds=0.83,
        language_model_only_requested=s.key in smoke.VISION,
        language_model_only=s.key in smoke.VISION,
    )
    result["receipt_sha256"] = smoke.sha(result)
    return result


def green_report():
    return dict(
        kind="synthetic",
        uuids=UUIDS[:],
        hardware=dict(family="Ada", cuda="12.9"),
        widths=dict.fromkeys(models.CHECKPOINTS, 8),
        effective_widths=dict.fromkeys(models.CHECKPOINTS, 8),
        snapshots={key: smoke.sha(key) for key in models.CHECKPOINTS},
        replicas={
            f"{s.name}-{i}.json": _replica(s.name, i, UUIDS[i * s.tp : (i + 1) * s.tp])
            for s in models.SETTINGS.values()
            for i in range(4 // s.tp)
        },
    )


def fake_launch(commands, target):
    assert target is smoke._worker
    for path, name, i, uuids, model in commands:
        smoke.save(path / f"{name}-{i}.json", _replica(name, i, uuids, model["width"]))


def test_grid_smoke_complete_and_verifies_vision_mode():
    report = green_report()
    assert len(report["replicas"]) == 26
    assert smoke.decision(report) == dict(decision="PASS", issues=[])
    for key in ("gemma26", "gemma31", "qwen36", "qwen38", "exaone45"):
        r = green_report()
        r["replicas"][f"{key}-off-1.json"]["language_model_only"] = False
        assert smoke.decision(r)["decision"] == "REVIEW"
    assert smoke._text_only(NS(text_only=True, llm=NS())) is None
    mm = NS(language_model_only=False)
    model = NS(multimodal_config=mm)
    pipe = NS(text_only=True, llm=NS(llm_engine=NS(model_config=model)))
    assert smoke._text_only(pipe) is False
    mm.language_model_only = True
    assert smoke._text_only(pipe) is True
    mm.get_limit_per_prompt = lambda modality: int(modality == "image")
    assert smoke._text_only(pipe) is False
    mm.get_limit_per_prompt = lambda modality: 0
    assert smoke._text_only(NS(text_only=True, llm=NS(model_config=model))) is True
    fallback = NS(llm_engine=NS(vllm_config=NS(model_config=model)))
    assert smoke._text_only(NS(text_only=True, llm=fallback)) is True


@pytest.mark.parametrize(
    "change",
    [
        dict(verified_inputs=7),
        dict(missing=1),
        dict(channels={"counted": 7, "unexpected": 1}),
        dict(missing_thought_count=1),
        dict(peak_gb=0),
        dict(peak_gb=float("nan")),
        dict(load_peak_gib=48.0),
        dict(total_gib=[32, 32]),
        dict(uuid=UUIDS[1:3]),
        dict(load_seconds=None),
        dict(batch_wall_seconds=0),
        dict(engine_width=4),
        dict(context=34906, capacity_input=34898),
        dict(max_input=2140),
        dict(capacity_input=34898),
        dict(capacity_output=7),
        dict(output_cap=16384),
        dict(capacity_seconds=0),
        dict(capacity_peak_gib=48.0),
    ],
)
def test_smoke_defects_stop_automatic_release(change):
    report = green_report()
    report["replicas"]["gemma26-on-0.json"].update(change)
    assert smoke.decision(report)["decision"] == "REVIEW"


def test_smoke_card_alias_and_replica_omission():
    report = green_report()
    report["uuids"][0] = report["uuids"][1]
    assert smoke.decision(report)["decision"] == "REVIEW"
    report = green_report()
    del report["replicas"]["granite8-on-3.json"]
    assert smoke.decision(report)["decision"] == "REVIEW"


@pytest.mark.parametrize("event", ["resume", "damage", "reallocated"])
def test_smoke_interrupted_during_second_replica(monkeypatch, tmp_path, event):
    work = tmp_path / "smoke"
    registry = {
        k: dict(path=str(tmp_path / k), sha256=smoke.sha(k), width=8) for k in models.CHECKPOINTS
    }
    with monkeypatch.context() as gate:
        gate.setitem(models.STUDY["switches"], "allow_inference", False)
        with pytest.raises(PermissionError):
            smoke.run_auto(work, registry)
    assert not work.exists()
    monkeypatch.setattr(smoke, "check_registry", lambda data: None)
    mock_uuids = UUIDS[:]
    monkeypatch.setattr(
        smoke, "_hardware", lambda: (dict(family="A6000", cuda="test"), mock_uuids)
    )
    monkeypatch.setattr(smoke, "versions", lambda: dict(mock=True))
    monkeypatch.setattr(smoke, "fingerprint", lambda: "s")
    calls = []

    def stop(commands, target):
        fake_launch(commands[:1], target)
        calls.append(commands[0][2])
        raise KeyboardInterrupt

    monkeypatch.setattr(smoke, "_spawn", stop)
    with pytest.raises(KeyboardInterrupt):
        smoke.run_auto(work, registry)

    def resume(commands, target):
        calls.extend(c[2] for c in commands)
        fake_launch(commands, target)

    monkeypatch.setattr(smoke, "_spawn", resume)
    if event == "damage":
        file = next(work.glob("*/*.json"))
        file.write_text("{}")
        with pytest.raises(smoke.IntegrityError):
            smoke.run_auto(work, registry)
        return
    if event == "reallocated":
        mock_uuids.reverse()
    report = smoke.run_auto(work, registry)
    assert report["decision"] == "PASS"
    assert smoke.run_auto(work, registry) == report
    assert len(calls) == (27 if event == "reallocated" else 26)
    assert calls[:2] == ([0, 0] if event == "reallocated" else [0, 1])


def test_calibration_splits_panels_and_external_views():
    stats = controller.technical(
        [
            dict(_row("N"), panel="natural"),
            dict(_row("N", "", "length"), panel="ncbi", view="named", O=models.OUTPUT_CAP),
            dict(_row("N"), panel="ncbi", view="anonymous"),
        ]
    )
    assert stats["panels"]["natural"]["truncated"] == 0
    assert stats["panels"]["ncbi/named"]["truncated"] == 1
    assert stats["panels"]["ncbi/anonymous"]["n"] == 1


def test_review_archive_explains_absent_thinking_measurements():
    from rq3.delivery import calibration_summary

    def stub(name, cap):
        normal = dict(_row("A"), setting=name, panel="natural")
        if name.endswith("-off"):
            return [normal]
        return [
            dict(normal, channel="missing"),
            dict(normal, channel="unexpected", label=None, invalid=True),
            dict(normal, missing=True, channel="missing", O=None, label=None),
        ]

    decision = controller.calibrate_weight("gemma26", stub)
    assert decision["decision"] == "REVIEW"
    public = calibration_summary({"weights": {"gemma26": decision}})
    joint = public["gemma26"]["rounds"][str(models.OUTPUT_CAP)]
    assert joint["gemma26-off"]["missing_thought_count"] == 0
    on = joint["gemma26-on"]
    for group in (on, on["panels"]["natural"], on["by_format"]["A"]):
        assert group["missing_thought_count"] == 2
        assert group["unexpected"] == 1
        assert group["missing"] == 1
