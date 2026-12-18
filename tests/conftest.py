"""Isolated release fixtures for simulated controller tests."""

import pytest

from ci_rasp import policy, round1
from ci_rasp.storage import write


@pytest.fixture
def simulated_release(tmp_path_factory, monkeypatch):
    # Only mocked lab tests request this. Never update a tracked config or digest.
    folder = tmp_path_factory.mktemp("simulated-release")
    cfg = policy.study()
    cfg.update(
        status="rq2-frozen",
        frozen=True,
        allow_training=True,
        allow_data_generation=True,
        allow_test_access=True,
    )
    write(folder / "study.json", cfg)
    monkeypatch.setattr(policy, "CONFIG", folder / "study.json")
    monkeypatch.setattr(round1, "PIN", folder / "fixture.sha256")
    round1.PIN.write_text(policy.release_id() + "\n")
