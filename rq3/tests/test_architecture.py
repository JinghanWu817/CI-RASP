import json

from ci_rasp.formats import FORMATS
from rq3.architecture import architecture, input_support, match
from rq3.models import SETTINGS


def test_cardinality_before_distance():
    left = [0, 3]
    right = [3, 6]
    assert match(left, right) == [(0, 0), (1, 1)]
    assert match([4, 2], [2, 4]) == [(0, 1), (1, 0)]
    assert match([0], [4]) == []


def fixture(n=5):
    for s in SETTINGS.values():
        for i in range(n):
            for f in FORMATS:
                for q in range(4):
                    lucky = f == "N" and s.key in ("granite8", "gemma26")
                    cheap = f == "MD" and s.family == "qwen"
                    yield dict(
                        setting=s.name,
                        block=str(i),
                        query=str(q),
                        panel="natural",
                        fmt=f,
                        h=i % 5 + 4,
                        dst_depth=2,
                        src_depth=4,
                        span=10,
                        answer="Yes" if q % 2 else "No",
                        vis_src="full",
                        vis_dst="none" if f == "JI" and i // 5 % 2 else "full",
                        distance=i + 5,
                        k_src=3 if cheap else 6,
                        k_dst=4 if cheap else 6,
                        correct=int(lucky or cheap),
                        T=1 if cheap else 5,
                    )


def test_condition_and_contrasts():
    rows = list(fixture())
    support = input_support(rows)
    assert support["qwen36-on"]["condition"]
    a = architecture(rows, draws=20)
    assert a["P-A"]["granite"]["estimate"] == 1
    assert a["P-B"]["CQ"]["estimate"] == 1
    assert a["P-B"]["cost"]["estimate"] < 0
    assert a["P-C"]["tested"] is False
    assert a["conditional_holm"]["P-C"] is None
    assert json.dumps(a, allow_nan=False)
    for r in rows:
        if r["fmt"] == "H":
            r["k_src"] = r["k_dst"] = None
    assert not input_support(rows)["qwen36-on"]["condition"]


def test_missing_is_local_to_one_comparison():
    rows = list(fixture())
    for r in rows:
        if r["setting"] == "granite8-off" and r["fmt"] == "N":
            r["correct"] = None
    a = architecture(rows, draws=10)
    assert a["P-A"]["granite"]["estimate"] is None
    assert a["P-A"]["gemma"]["estimate"] == 1
    assert a["P-B"]["CQ"]["estimate"] == 1


def test_unsupported_short_channel_condition_keeps_the_holm_slot_without_a_raw_test():
    rows = list(fixture(30))
    for r in rows:
        r["k_src"] = r["k_dst"] = 7
        if r["fmt"] == "MD" and int(r["block"]) % 2:
            r.update(correct=0, T=5)
    a = architecture(rows, draws=100)
    pb = a["P-B"]
    assert not pb["condition"] and not pb["cost_condition"]
    assert pb["CQ"]["estimate"] == 0.5 and pb["cost"]["estimate"] < 0
    assert pb["CQ"]["p"] is pb["cost"]["p"] is None
    assert pb["status"] == pb["cost_status"] == "unsupported"
    assert a["conditional_holm"]["CQ"] is a["conditional_holm"]["cost"] is None
    assert a["P-C"]["status"] == "unsupported"


def test_supported_pc_and_missing():
    rows = list(fixture(70))
    for r in rows:
        if r["setting"].startswith("gemma") and r["fmt"] == "JI":
            r["correct"] = int(r["vis_dst"] == "full" and int(r["block"]) % 3 > 0)
    a = architecture(rows, draws=25)
    assert a["P-C"]["tested"] and a["P-C"]["effect"]["estimate"] > 0
    for r in rows:
        if r["setting"] == "gemma26-on":
            r["T"] = None
    assert architecture(rows, draws=10)["conditional_holm"]["cost"] is None
