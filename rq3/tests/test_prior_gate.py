"""The NCBI prior channel amendment changes adjudication only."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from rq3 import models
from rq3.external_stats import _quartet


def _prior(key="granite8", text="</think>Yes"):
    setting = models.SETTINGS[key + "-off"]
    tok = SimpleNamespace(decode=lambda *a, **kw: text)
    parsed = models.parse(setting, tok, [1, 2, 0], "stop", {0})
    return dict(
        parsed,
        setting=setting.name,
        split="calibration",
        panel="ncbi",
        kind="ncbi",
        view="prior",
        variant="prior",
        fmt="prior",
        missing=False,
        L=80,
        I=80,
        U=80 + parsed["O"],
    )


def _pair(key, priors):
    tree = dict(_prior(key, "Yes"), fmt="N", variant="scientific", view="scientific")
    return {
        key + "-off": [tree, *priors],
        key + "-on": [dict(tree, setting=key + "-on", channel="empty", T=0)],
    }


@pytest.mark.parametrize("key", ["gemma26", "granite8"])
def test_natural_stop_prior_only_review_is_replayable(key):
    prior = _prior(key)
    valid = _prior(key, "Yes")
    pair = _pair(key, [prior] + [valid] * 15)
    before = deepcopy(pair)
    assert models.decision(pair, models.OUTPUT_CAP, allow_prior_exception=False) == "REVIEW"
    assert models.decision(pair, models.OUTPUT_CAP) == "PASS"
    assert pair == before
    assert prior["channel"] == "unexpected" and prior["invalid"] and prior["label"] is None
    stats = models.parse_stats(pair[key + "-off"])["prior"]
    assert stats["unexpected"] == stats["invalid"] == 1
    assert stats["parse_rate"] == 15 / 16
    # The same invalid answer in the test set counts as wrong at its full cost.
    scored = _quartet(
        [dict(prior, split="test", correct=0)] + [dict(valid, split="test", correct=1)] * 3,
        models.SETTINGS[key + "-off"],
    )
    assert scored["J"][0] == 0 and scored["accuracy"][0] == 0.75
    assert scored["O"][0] == 3 and scored["U"][0] == 83


def test_prior_exception_requires_complete_off_receipt():
    original = _prior()
    setting = models.SETTINGS["granite8-off"]
    for key in original:
        bad = original.copy()
        del bad[key]
        assert not models.prior_exception(setting, bad), key
    for key in ("granite8-on", "granite30-off", "qwen36-off"):
        assert not models.prior_exception(models.SETTINGS[key], dict(original, setting=key))
    for changes in (
        dict(panel="natural"),
        dict(kind="paired"),
        dict(view="anonymous"),
        dict(variant="permuted"),
        dict(fmt="N"),
        dict(split="test"),
        dict(setting="gemma26-off"),
        dict(missing=True),
        dict(thought_start=0),
        dict(T=0),
        dict(refusal=True),
        dict(label="Yes", invalid=False),
        dict(invalid=False),
        dict(finish="repetition"),
        dict(finish="length", truncated=True, O=models.OUTPUT_CAP, U=80 + models.OUTPUT_CAP),
        dict(truncated=True),
        dict(channel="missing"),
        dict(O=0, U=80),
        dict(O=True, U=81),
        dict(O=models.OUTPUT_CAP + 1, U=81 + models.OUTPUT_CAP),
        dict(L=79),
        dict(I=0, L=0, U=3),
        dict(U=84),
    ):
        row = dict(original, **changes)
        assert not models.prior_exception(setting, row), changes
        assert models.decision(_pair("granite8", [row]), models.OUTPUT_CAP) == "REVIEW", changes


def test_prior_exception_does_not_mask_other_failures():
    for name in ("granite8-off", "granite8-on"):
        pair = _pair("granite8", [_prior()])
        pair[name][0].update(channel="unexpected", label=None, invalid=True, T=None)
        assert models.decision(pair, models.OUTPUT_CAP) == "REVIEW"
