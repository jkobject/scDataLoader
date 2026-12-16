"""Keep regular tests independent of external data and the user's Lamin settings."""

import os
import tempfile

import pytest

_settings = tempfile.TemporaryDirectory()
os.environ["LAMIN_SETTINGS_DIR"] = _settings.name


@pytest.fixture
def ontology_db(monkeypatch):
    """Create an isolated database only when running the full integration test."""
    if os.environ.get("SCDATALOADER_RUN_INTEGRATION") != "1":
        pytest.skip("set SCDATALOADER_RUN_INTEGRATION=1 to download ontology data")

    import lamindb as ln

    monkeypatch.chdir(_settings.name)
    ln.setup.init(
        storage=f"{_settings.name}/storage", name="test-scdataloader", modules="bionty"
    )
