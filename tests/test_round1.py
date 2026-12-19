import pytest
from ci_rasp import round1
from ci_rasp.policy import ROOT


def test_offline_requires_every_test_module_and_no_skips(tmp_path):
    path = tmp_path / "report.xml"
    cases = "".join(
        f'<testcase classname="tests.{p.stem}.Example" />'
        for p in (ROOT / "tests").glob("test_*.py")
    )
    path.write_text(f"<testsuite>{cases}</testsuite>")
    assert round1._test_count(path) == cases.count("<testcase")
    for bad in ("", "<testcase/>", cases + "<testcase><skipped/></testcase>"):
        path.write_text(f"<testsuite>{bad}</testsuite>")
        with pytest.raises(RuntimeError):
            round1._test_count(path)
