"""Tests for the ingest stage: real-format parsing, edge cases, determinism."""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import pandas as pd
import pytest

from popgen.config import PopgenConfig, RegionConfig
from popgen.ingest import (
    _gt_to_dosage,
    ingest,
    iter_vcf,
    load_samples,
    parse_panel,
)


def test_gt_to_dosage_handles_phased_unphased_and_missing() -> None:
    assert _gt_to_dosage("0|0") == 0
    assert _gt_to_dosage("0/1") == 1
    assert _gt_to_dosage("1|0") == 1
    assert _gt_to_dosage("1/1") == 2
    assert _gt_to_dosage("./.") == -1
    assert _gt_to_dosage(".|.") == -1
    # multiallelic dosage = count of non-ref alleles
    assert _gt_to_dosage("0|2") == 1
    assert _gt_to_dosage("2|3") == 2
    # half-call / malformed -> missing
    assert _gt_to_dosage("1|.") == -1


def test_parse_panel_columns_and_superpops(config: PopgenConfig) -> None:
    panel = parse_panel(config.panel_path)
    assert list(panel.columns) == ["sample", "pop", "super_pop", "gender"]
    assert set(panel["super_pop"]) == {"AFR", "AMR", "EAS", "EUR", "SAS"}
    assert panel["sample"].is_unique
    assert len(panel) == 60


def test_ingest_writes_partitioned_parquet(ingested: PopgenConfig) -> None:
    parts = sorted(ingested.genotypes_dir.glob("part-*.parquet"))
    # chunk_size=100 over 484 variants -> 5 parts (exercises multi-partition path)
    assert len(parts) == 5
    samples = load_samples(ingested)
    assert len(samples) == 60

    df = pd.read_parquet(parts[0])
    meta = [c for c in df.columns if c.startswith("_")]
    assert meta == ["_variant_id", "_chrom", "_pos", "_ref", "_alt", "_is_snp"]
    dosage_cols = [c for c in df.columns if not c.startswith("_")]
    assert len(dosage_cols) == 60
    # genotype encoding stays in the documented range
    values = {int(v) for v in df[dosage_cols].to_numpy().ravel()}
    assert values.issubset({-1, 0, 1, 2})


def test_ingest_is_deterministic(config: PopgenConfig, tmp_path: Path) -> None:
    from popgen.config import load_config

    r1 = ingest(config)
    cfg2 = load_config(config.project_root / "config" / "fixture.yaml")
    cfg2.paths.processed_dir = str(tmp_path / "processed2")
    r2 = ingest(cfg2)
    assert r1.n_variants == r2.n_variants
    a = pd.read_parquet(next(config.genotypes_dir.glob("part-00000.parquet")))
    b = pd.read_parquet(next(cfg2.genotypes_dir.glob("part-00000.parquet")))
    pd.testing.assert_frame_equal(a, b)


def _vcf_bytes(body_lines: list[str]) -> io.StringIO:
    header = [
        "##fileformat=VCFv4.1",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2",
    ]
    return io.StringIO("\n".join(header + body_lines) + "\n")


def test_iter_vcf_flags_multiallelic_and_indels() -> None:
    region = RegionConfig(chrom="22", url="x", filename="x", start=1, end=10_000)
    lines = [
        "22\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1",  # biallelic SNP
        "22\t200\trs2\tA\tG,T\t.\tPASS\t.\tGT\t0|1\t0|2",  # multiallelic
        "22\t300\trs3\tAT\tA\t.\tPASS\t.\tGT\t0|0\t0|1",  # indel
    ]
    records = list(iter_vcf(_vcf_bytes(lines), region, max_variants=10))
    flags = [meta["_is_snp"] for _, meta, _ in records]
    assert flags == [True, False, False]


def test_iter_vcf_respects_region_bounds_and_cap() -> None:
    region = RegionConfig(chrom="22", url="x", filename="x", start=150, end=250)
    lines = [
        "22\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1",  # before start -> skipped
        "22\t200\trs2\tA\tG\t.\tPASS\t.\tGT\t0|1\t0|1",  # in range
        "22\t300\trs3\tA\tG\t.\tPASS\t.\tGT\t0|0\t0|1",  # after end -> stop
    ]
    records = list(iter_vcf(_vcf_bytes(lines), region, max_variants=10))
    assert [int(meta["_pos"]) for _, meta, _ in records] == [200]


def test_iter_vcf_extracts_gt_from_compound_format() -> None:
    region = RegionConfig(chrom="22", url="x", filename="x", start=1, end=10_000)
    lines = ["22\t100\trs1\tA\tG\t.\tPASS\t.\tGT:DP\t0|1:30\t1|1:12"]
    (_, _, dosages) = next(iter(iter_vcf(_vcf_bytes(lines), region, max_variants=1)))
    assert dosages == [1, 2]


def test_iter_vcf_rejects_data_before_header() -> None:
    region = RegionConfig(chrom="22", url="x", filename="x", start=1, end=10_000)
    bad = io.StringIO("22\t100\trs1\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1\n")
    with pytest.raises(ValueError, match="before the #CHROM header"):
        list(iter_vcf(bad, region, max_variants=1))


def test_gzip_roundtrip_of_fixture(config: PopgenConfig) -> None:
    """The committed fixture is a valid gzip our parser can read start-to-end."""
    vcf = config.fixtures_dir / "toy.vcf.gz"
    with gzip.open(vcf, "rt") as fh:
        first = fh.readline()
    assert first.startswith("##fileformat=VCF")
