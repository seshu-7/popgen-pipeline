"""Pandera data-quality checks on the parsed frames.

The schemas assert column dtypes, the allowed chromosome/allele vocabularies, the
genotype encoding range, panel categories, and that sample IDs in the genotype matrix
actually join to the panel (a broken join would silently drop samples downstream).
``tests/test_validate.py`` also feeds in deliberately corrupted frames to check the
schemas reject them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandera as pa
from pandera.errors import SchemaError

from popgen.config import PopgenConfig
from popgen.ingest import load_samples, parse_panel
from popgen.utils import get_logger

logger = get_logger(__name__)

SUPER_POPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
ALLOWED_CHROMS = [str(i) for i in range(1, 23)] + ["X", "Y", "MT"]
ALLOWED_DOSAGES = [-1, 0, 1, 2]

# VCF ALT grammar: a comma-separated list where each allele is a nucleotide run,
# a symbolic allele (``<CN0>``, ``<INS>``, ...), a ``*`` spanning deletion, or ``.``.
# Real 1000G VCFs mix concrete SNP/indel alleles with symbolic structural variants;
# the latter are valid data (later filtered out as non-SNP), not corruption.
_ALT_ALLELE = r"(?:[ACGTN]+|<[^,<>]+>|\*|\.)"
ALT_PATTERN = rf"^{_ALT_ALLELE}(?:,{_ALT_ALLELE})*$"

META_COLUMNS = ["_variant_id", "_chrom", "_pos", "_ref", "_alt", "_is_snp"]


# --- schemas ------------------------------------------------------------------

panel_schema = pa.DataFrameSchema(
    {
        "sample": pa.Column(pa.String, unique=True, nullable=False),
        "pop": pa.Column(pa.String, nullable=False),
        "super_pop": pa.Column(pa.String, pa.Check.isin(SUPER_POPS), nullable=False),
        "gender": pa.Column(pa.String, pa.Check.isin(["male", "female"]), nullable=True),
    },
    strict=False,
    coerce=True,
    name="panel",
)

variant_metadata_schema = pa.DataFrameSchema(
    {
        "_variant_id": pa.Column(pa.String, nullable=False),
        "_chrom": pa.Column(pa.String, pa.Check.isin(ALLOWED_CHROMS), nullable=False),
        "_pos": pa.Column(pa.Int, pa.Check.gt(0), nullable=False),
        "_ref": pa.Column(pa.String, pa.Check.str_matches(r"^[ACGTN]+$"), nullable=False),
        "_alt": pa.Column(pa.String, pa.Check.str_matches(ALT_PATTERN), nullable=False),
        "_is_snp": pa.Column(pa.Bool, nullable=False),
    },
    strict=False,
    coerce=True,
    name="variant_metadata",
)


def genotype_schema(samples: list[str]) -> pa.DataFrameSchema:
    """Build a schema asserting every sample column is an integer dosage in range."""
    return pa.DataFrameSchema(
        {
            # int8 is exactly what the ingest stage emits; a string/float column
            # (wrong dtype) or an out-of-range value both fail here.
            s: pa.Column("int8", pa.Check.isin(ALLOWED_DOSAGES), nullable=False, coerce=False)
            for s in samples
        },
        strict=False,
        name="genotypes",
    )


@dataclass(frozen=True)
class ValidationReport:
    n_variants: int
    n_samples: int
    n_panel_samples: int
    n_parts: int


# --- checks -------------------------------------------------------------------


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Validate the sample panel; returns the (coerced) frame or raises SchemaError."""
    return panel_schema.validate(panel, lazy=False)


def validate_variant_metadata(df: pd.DataFrame) -> pd.DataFrame:
    return variant_metadata_schema.validate(df[META_COLUMNS], lazy=False)


def validate_genotypes(df: pd.DataFrame, samples: list[str]) -> pd.DataFrame:
    return genotype_schema(samples).validate(df[samples], lazy=False)


def validate_join(genotype_samples: list[str], panel: pd.DataFrame) -> None:
    """Assert every genotyped sample has a population label in the panel."""
    missing = set(genotype_samples) - set(panel["sample"])
    if missing:
        example = sorted(missing)[:5]
        raise SchemaError(
            panel_schema,
            panel,
            f"{len(missing)} genotyped samples are absent from the panel "
            f"(join would drop them), e.g. {example}",
        )


def validate(cfg: PopgenConfig) -> ValidationReport:
    """Validate all ingested artifacts end-to-end. Raises on the first violation."""
    panel = validate_panel(parse_panel(cfg.panel_path))
    samples = load_samples(cfg)
    validate_join(samples, panel)

    parts = sorted(cfg.genotypes_dir.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no genotype parts found under {cfg.genotypes_dir}")

    n_variants = 0
    for part in parts:
        df = pd.read_parquet(part)
        validate_variant_metadata(df)
        validate_genotypes(df, samples)
        n_variants += len(df)

    report = ValidationReport(
        n_variants=n_variants,
        n_samples=len(samples),
        n_panel_samples=len(panel),
        n_parts=len(parts),
    )
    logger.info(
        "validation passed: %d variants x %d samples across %d parts (panel=%d)",
        report.n_variants,
        report.n_samples,
        report.n_parts,
        report.n_panel_samples,
    )
    return report
