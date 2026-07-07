"""CLI contract tests using Typer's CliRunner (no network — fixture config)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from popgen.cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


def _temp_config(tmp_path: Path) -> Path:
    """Write a fixture-based config with absolute paths pointing into tmp_path."""
    raw = yaml.safe_load((REPO_ROOT / "config" / "fixture.yaml").read_text())
    raw["paths"]["raw_dir"] = str(REPO_ROOT / "data" / "fixtures")
    raw["paths"]["fixtures_dir"] = str(REPO_ROOT / "data" / "fixtures")
    raw["paths"]["processed_dir"] = str(tmp_path / "processed")
    raw["paths"]["artifacts_dir"] = str(tmp_path / "artifacts")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    return cfg_path


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.stdout


def test_cli_run_full_pipeline(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    result = runner.invoke(app, ["run", "--config", str(cfg)])
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["stage"] == "run"
    assert payload["accuracy"] > 0.7


def test_cli_individual_stages(tmp_path: Path) -> None:
    cfg = str(_temp_config(tmp_path))
    for stage in ("ingest", "validate", "process", "analyze"):
        result = runner.invoke(app, [stage, "--config", cfg])
        assert result.exit_code == 0, f"{stage} failed: {result.stdout}"
        payload = json.loads(result.stdout)
        assert payload["stage"] == stage


def test_cli_missing_config_errors(tmp_path: Path) -> None:
    result = runner.invoke(app, ["ingest", "--config", str(tmp_path / "nope.yaml")])
    assert result.exit_code != 0
