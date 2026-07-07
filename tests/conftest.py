"""Shared test fixtures.

All tests run against the tiny committed fixture (``data/fixtures/``) and never
touch the network — the fixture config's ``raw_dir`` already contains the data, so
ingest's download step is a no-op. Processed artifacts are redirected to a
per-test ``tmp_path`` so tests are isolated and leave no residue in the repo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from popgen.config import PopgenConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_CONFIG = REPO_ROOT / "config" / "fixture.yaml"


@pytest.fixture
def config(tmp_path: Path) -> PopgenConfig:
    """A fixture-backed config with processed/artifact dirs redirected to tmp_path."""
    cfg = load_config(FIXTURE_CONFIG)
    cfg.paths.processed_dir = str(tmp_path / "processed")
    cfg.paths.artifacts_dir = str(tmp_path / "artifacts")
    return cfg


@pytest.fixture
def ingested(config: PopgenConfig) -> PopgenConfig:
    """Config after the ingest stage has run on the fixture."""
    from popgen.ingest import ingest

    ingest(config)
    return config


@pytest.fixture
def processed(ingested: PopgenConfig) -> PopgenConfig:
    """Config after ingest + Dask processing have run."""
    from popgen.process import process

    process(ingested)
    return ingested


@pytest.fixture
def analyzed(processed: PopgenConfig) -> PopgenConfig:
    """Config after ingest + process + analyze have run (model artifact on disk)."""
    from popgen.analyze import analyze

    analyze(processed)
    return processed
