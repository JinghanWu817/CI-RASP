from zipfile import ZipFile
import pytest
from ci_rasp.formal_report import _archive, package_formal
from ci_rasp.storage import write, sha


def test_stopped_reports_and_no_private_data(tmp_path):
    write(
        tmp_path / "preflight.json",
        dict(hostname="private", gpu=dict(model="RTX A6000", driver="500.01", serial="private")),
    )
    path = package_formal(tmp_path, status="STOPPED", phase="gpu")
    with ZipFile(path) as z:
        assert b"private" not in z.read("preflight.json")
        assert b"RTX A6000" in z.read("preflight.json")
        assert b"500.01" in z.read("preflight.json")
    assert path.with_suffix(".zip.sha256").read_text().split()[0] == sha(path)
    with pytest.raises(ValueError):
        package_formal(tmp_path, status="COMPLETE", phase="archive")


def test_bad_sidecar_never_overwrites_existing_zip(tmp_path, monkeypatch):
    path = _archive(tmp_path, "STOPPED", {"status.json": b"{}"})

    def fail(*_):
        raise OSError("read-only")

    monkeypatch.setattr("ci_rasp.formal_report.atomic", fail)
    with pytest.raises(OSError):
        _archive(tmp_path, "STOPPED", {"status.json": b"{}"})
    assert list(tmp_path.glob("*.zip")) == [path]
