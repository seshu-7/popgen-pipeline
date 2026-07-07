"""End-to-end pipeline test on the committed fixture."""

from __future__ import annotations

from pathlib import Path

from popgen.config import PopgenConfig
from popgen.pipeline import run_pipeline


def test_run_pipeline_end_to_end(config: PopgenConfig) -> None:
    summary = run_pipeline(config)

    # summary is well-formed
    assert summary["n_samples"] == 60
    assert summary["n_variants_ingested"] == 484
    assert summary["n_variants_kept"] > 100
    assert summary["accuracy"] > 0.7

    # every stage's artifact landed on disk
    assert (config.genotypes_dir / "part-00000.parquet").exists()
    assert config.variant_stats_path.exists()
    assert config.feature_matrix_path.exists()
    assert config.model_path.exists()
    assert config.metrics_path.exists()
    assert config.pca_coords_path.exists()


def test_run_pipeline_is_deterministic(config: PopgenConfig, tmp_path: Path) -> None:
    from popgen.config import load_config

    s1 = run_pipeline(config)
    cfg2 = load_config(config.project_root / "config" / "fixture.yaml")
    cfg2.paths.processed_dir = str(tmp_path / "p2")
    cfg2.paths.artifacts_dir = str(tmp_path / "a2")
    s2 = run_pipeline(cfg2)
    assert s1["accuracy"] == s2["accuracy"]
    assert s1["macro_f1"] == s2["macro_f1"]
    assert s1["n_variants_kept"] == s2["n_variants_kept"]


def test_run_pipeline_skip_validate(config: PopgenConfig) -> None:
    summary = run_pipeline(config, do_validate=False)
    assert summary["accuracy"] > 0.7
