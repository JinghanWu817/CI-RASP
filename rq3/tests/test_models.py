import pytest

from rq3.models import SETTINGS, check_mode, decision, messages, parse, plan


def test_budget_and_modes():
    p = plan()
    assert p["requests"] == {"test": 156400, "calibration": 6592, "total": 162992}
    assert len(p["settings"]) == 11
    assert p["settings"]["gemma26-on"]["test"] == 22000
    assert p["settings"]["granite8-on"]["calibration"] == 736
    assert p["settings"]["qwen36-on"]["test"] == 15600
    assert SETTINGS["granite8-off"].template == {"enable_thinking": False, "low_effort": False}
    assert SETTINGS["qwen38-off"].params(4, 4096)["temperature"] == 0.7
    assert SETTINGS["exaone45-off"].params(4, 4096)["presence_penalty"] == 1.5
    assert p["switches"] == dict(
        frozen=True, allow_data_generation=True, allow_test_access=True, allow_inference=True
    )


def test_query_blind():
    a = dict(fmt="MD", names=["v01", "v23", "v02"], levels=[1, 2, 2], src="v23", dst="v01")
    m1, b = messages(a)
    m2, c = messages(dict(a, dst="v02"))
    assert c == b and b.endswith("\n")
    assert (
        m1[1]["content"].split("\n\nQuestion")[0]
        == m2[1]["content"].split("\n\nQuestion")[0]
        == "Concept tree\n" + b[:-1]
    )


def test_prefills():
    for s in SETTINGS.values():
        suffix = "<think>\n" if s.on else "</think>\n\n"
        if s.family == "gemma":
            suffix = (
                "<|turn>system\n"
                + ("<|think|>\n" if s.on else "")
                + "<turn|>\n<|turn>model\n"
                + ("" if s.on else "<|channel>thought\n<channel|>")
            )
        check_mode(s, suffix)
    with pytest.raises(ValueError):
        check_mode(SETTINGS["granite8-off"], "<think>\n")
    with pytest.raises(ValueError):
        check_mode(SETTINGS["gemma26-on"], "<|turn>model\n<|channel>thought\n<channel|>")


class Toy:
    eos_token_id = 0

    def decode(self, ids, **kwargs):
        return "".join(
            [
                "<eos>",
                "Yes",
                "No",
                "<|channel>",
                "thought",
                "\n",
                "<channel|>",
                "private",
                "</think>",
                "<think>",
                "Not Yes",
                "thought\nprivate",
            ][i]
            for i in ids
        )


@pytest.mark.parametrize(
    "setting,tokens,finish,answer,cost",
    [
        ("gemma26-on", [3, 4, 5, 7, 6, 1, 0], "stop", "Yes", 1),
        ("gemma26-on", [3, 4, 5, 6, 1, 0], "stop", "Yes", 0),
        ("gemma26-on", [3, 11, 6, 1, 0], "stop", "Yes", None),
        ("granite8-on", [7, 8, 5, 2, 0], "stop", "No", 1),
        ("qwen36-on", [8, 1, 0], "stop", "Yes", 0),
        ("qwen36-on", [7, 7], "length", None, 2),
        ("granite8-on", [1, 0], "stop", None, None),
        ("gemma26-on", [3, 4, 5, 7, 7], "length", None, 2),
        ("gemma26-off", [3, 4, 5, 7, 6, 1], "stop", None, None),
        ("glm47-off", [1, 0], "length", None, None),
        ("qwen38-off", [10, 0], "stop", None, None),
        ("exaone45-off", [2, 5, 0], "stop", "No", None),
    ],
)
def test_actual_generated_channel(setting, tokens, finish, answer, cost):
    r = parse(SETTINGS[setting], Toy(), tokens, finish, {0})
    assert r["label"] == answer and r["T"] == cost
    assert r["O"] == len(tokens) and r["invalid"] == (answer is None)
    assert "private" not in repr(r)


def test_cap_is_weight_wide():
    good = dict(O=1, truncated=False, missing=False, T=0)
    paired = {"gemma26-on": [good], "gemma26-off": [dict(good, T=None)]}
    assert decision(paired, 4096) == "PASS"
    assert decision(dict(paired, **{"gemma26-on": [dict(good, O=3800)]}), 4096) == "REPEAT_8192"
    assert decision(dict(paired, **{"gemma26-off": [dict(good, truncated=True)]}), 8192) == "REVIEW"
    assert decision({"gemma26-on": [good]}, 4096) == "REVIEW"
    assert decision(dict(paired, **{"gemma26-on": [dict(good, T=None)]}), 4096) == "REVIEW"
