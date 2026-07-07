"""Typed configuration for a run.

One YAML file (``config/config.yaml``) is parsed into these Pydantic models, so a
bad value fails at load time instead of somewhere deep in a Dask graph. Using plain
YAML + Pydantic rather than Hydra keeps the "one file reproduces the run" story
simple; the reasoning is in ``docs/architecture.md``.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class RegionConfig(BaseModel):
    """A genomic region to ingest from a single chromosome VCF."""

    chrom: str = Field(..., description="Chromosome name as it appears in the VCF, e.g. '22'.")
    url: str = Field(..., description="Public URL of the bgzipped VCF for this chromosome.")
    filename: str = Field(..., description="Local filename to save the download as.")
    start: int = Field(1, ge=1, description="1-based inclusive start position (bp).")
    end: int = Field(..., ge=1, description="1-based inclusive end position (bp).")

    @model_validator(mode="after")
    def _check_bounds(self) -> RegionConfig:
        if self.end < self.start:
            raise ValueError(f"region end ({self.end}) must be >= start ({self.start})")
        return self


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    artifacts_dir: str = "data/artifacts"
    fixtures_dir: str = "data/fixtures"


class DataConfig(BaseModel):
    genome_build: str = Field("GRCh37", description="Reference build of the source VCFs.")
    release: str = Field("20130502", description="1000 Genomes release tag.")
    panel_url: str
    panel_filename: str
    regions: list[RegionConfig] = Field(..., min_length=1)
    max_variants: int = Field(
        5000, ge=1, description="Cap on variants parsed per region for a bounded, reproducible run."
    )


class ProcessConfig(BaseModel):
    chunk_size: int = Field(2000, ge=1, description="Variants per Dask partition / parquet part.")
    maf_threshold: float = Field(
        0.01, ge=0.0, le=0.5, description="Minimum minor-allele frequency."
    )
    max_missingness: float = Field(
        0.05, ge=0.0, le=1.0, description="Drop variants with more than this fraction missing."
    )


class ClassifierConfig(BaseModel):
    C: float = Field(1.0, gt=0.0, description="Inverse L2 regularization strength.")
    max_iter: int = Field(2000, ge=1)


class AnalyzeConfig(BaseModel):
    n_components: int = Field(20, ge=2, description="Number of PCA components.")
    test_size: float = Field(0.25, gt=0.0, lt=1.0, description="Held-out fraction for evaluation.")
    classifier: ClassifierConfig = ClassifierConfig()


class ServeConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)


class ComputeConfig(BaseModel):
    n_workers: int = Field(4, ge=1, description="Dask worker/thread count for out-of-core stages.")


class PopgenConfig(BaseModel):
    """Top-level config object; the single source of truth for a run."""

    seed: int = Field(42, ge=0)
    paths: PathsConfig = PathsConfig()
    data: DataConfig
    process: ProcessConfig = ProcessConfig()
    analyze: AnalyzeConfig = AnalyzeConfig()
    serve: ServeConfig = ServeConfig()
    compute: ComputeConfig = ComputeConfig()

    # Populated by ``load_config``; not part of the YAML.
    project_root: Path = Field(default_factory=Path.cwd, exclude=True)

    # --- resolved path helpers -------------------------------------------------
    def _resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else (self.project_root / p)

    @property
    def raw_dir(self) -> Path:
        return self._resolve(self.paths.raw_dir)

    @property
    def processed_dir(self) -> Path:
        return self._resolve(self.paths.processed_dir)

    @property
    def artifacts_dir(self) -> Path:
        return self._resolve(self.paths.artifacts_dir)

    @property
    def fixtures_dir(self) -> Path:
        return self._resolve(self.paths.fixtures_dir)

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    @property
    def feature_matrix_path(self) -> Path:
        return self.processed_dir / "feature_matrix.parquet"

    @property
    def variant_stats_path(self) -> Path:
        return self.processed_dir / "variant_stats.parquet"

    @property
    def genotypes_dir(self) -> Path:
        return self.processed_dir / "genotypes"

    @property
    def panel_path(self) -> Path:
        return self.raw_dir / self.data.panel_filename

    @property
    def pca_coords_path(self) -> Path:
        return self.artifacts_dir / "pca_coords.parquet"


def load_config(path: str | Path) -> PopgenConfig:
    """Load and validate the YAML config at ``path``.

    The project root is inferred as the parent of the directory containing the
    config file (i.e. ``<root>/config/config.yaml`` -> ``<root>``), so every
    relative path in the config resolves consistently no matter the CWD.
    """
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    cfg = PopgenConfig.model_validate(raw)
    # <root>/config/config.yaml -> root
    cfg.project_root = config_path.parent.parent
    return cfg
