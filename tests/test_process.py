"""Tests for the Dask out-of-core processing stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from popgen.config import PopgenConfig, load_config
from popgen.ingest import ingest
from popgen.process import (
    _variant_stats_partition,
    compute_variant_stats,
    load_feature_matrix,
    process,
)


def test_variant_stats_partition_math() -> None:
    pdf = pd.DataFrame(
        {
            "_variant_id": ["v1", "v2"],
            "_chrom": ["22", "22"],
            "_pos": [100, 200],
            "_is_snp": [True, True],
            "S1": np.array([0, 0], dtype="int8"),
            "S2": np.array([1, 0], dtype="int8"),
            "S3": np.array([2, 0], dtype="int8"),
            "S4": np.array([-1, -1], dtype="int8"),
        }
    )
    out = _variant_stats_partition(pdf, ["S1", "S2", "S3", "S4"])
    r0 = out.iloc[0]
    assert r0["n_called"] == 3
    assert r0["n_missing"] == 1
    assert r0["missingness"] == 0.25
    assert r0["alt_af"] == 0.5  # (0+1+2)/(2*3)
    assert r0["maf"] == 0.5
    # v2: all ref among called -> af 0
    assert out.iloc[1]["alt_af"] == 0.0


def test_process_filters_edge_variants(processed: PopgenConfig) -> None:
    stats = pd.read_parquet(processed.variant_stats_path)
    by_id = stats.set_index("_variant_id")
    # multiallelic + indel are not biallelic SNPs -> not kept
    assert not by_id.loc["rs_multi", "keep"]
    assert not by_id.loc["rs_indel", "keep"]
    # monomorphic -> MAF 0 -> not kept
    assert not by_id.loc["rs_mono", "keep"]
    # high-missingness -> not kept
    assert not by_id.loc["rs_highmiss", "keep"]


def test_feature_matrix_shape_and_imputation(processed: PopgenConfig) -> None:
    x, meta = load_feature_matrix(processed)
    assert x.shape[0] == 60  # samples
    assert x.shape[1] > 100  # a healthy pruned SNP set survives
    # imputation removed all missing sentinels; no NaN, nothing below 0
    assert not np.isnan(x.to_numpy()).any()
    assert (x.to_numpy() >= 0).all()
    assert list(meta["super_pop"].unique()) != []
    assert set(meta["sample"]) == set(x.index)


def test_stats_invariant_to_chunk_size(config: PopgenConfig, tmp_path: Path) -> None:
    """Different partitioning must not change per-variant statistics."""
    from popgen.ingest import load_samples

    ingest(config)
    s1 = compute_variant_stats(config, load_samples(config)).sort_values("_variant_id")

    cfg2 = load_config(config.project_root / "config" / "fixture.yaml")
    cfg2.paths.processed_dir = str(tmp_path / "p2")
    cfg2.process.chunk_size = 37  # deliberately different partition boundaries
    ingest(cfg2)
    s2 = compute_variant_stats(cfg2, load_samples(cfg2)).sort_values("_variant_id")

    pd.testing.assert_frame_equal(
        s1.reset_index(drop=True), s2.reset_index(drop=True), check_like=True
    )


def test_process_is_deterministic(config: PopgenConfig, tmp_path: Path) -> None:
    ingest(config)
    process(config)
    x1, m1 = load_feature_matrix(config)

    cfg2 = load_config(config.project_root / "config" / "fixture.yaml")
    cfg2.paths.processed_dir = str(tmp_path / "p2")
    ingest(cfg2)
    process(cfg2)
    x2, m2 = load_feature_matrix(cfg2)

    pd.testing.assert_frame_equal(x1, x2)
    pd.testing.assert_frame_equal(m1, m2)
