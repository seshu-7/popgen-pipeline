"""Validation tests.

Clean fixture data should pass every schema; corrupted frames (out-of-range genotype,
wrong dtype, broken join, unexpected null, illegal chromosome/allele) should be
rejected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError

from popgen.config import PopgenConfig
from popgen.validate import (
    validate,
    validate_genotypes,
    validate_join,
    validate_panel,
    validate_variant_metadata,
)


def _good_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sample": ["S1", "S2", "S3"],
            "pop": ["YRI", "GBR", "CHB"],
            "super_pop": ["AFR", "EUR", "EAS"],
            "gender": ["male", "female", "male"],
        }
    )


def _good_meta() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "_variant_id": ["rs1", "rs2"],
            "_chrom": ["22", "22"],
            "_pos": [16050075, 16050200],
            "_ref": ["A", "AT"],
            "_alt": ["G", "A"],
            "_is_snp": [True, False],
        }
    )


def _good_genotypes() -> pd.DataFrame:
    return pd.DataFrame(
        {"S1": np.array([0, 1, 2, -1], dtype="int8"), "S2": np.array([2, 2, 0, 0], dtype="int8")}
    )


# --- positive -----------------------------------------------------------------


def test_end_to_end_validation_passes_on_fixture(ingested: PopgenConfig) -> None:
    report = validate(ingested)
    assert report.n_variants == 484
    assert report.n_samples == 60
    assert report.n_panel_samples == 60
    assert report.n_parts == 5


def test_clean_frames_pass() -> None:
    validate_panel(_good_panel())
    validate_variant_metadata(_good_meta())
    validate_genotypes(_good_genotypes(), ["S1", "S2"])
    validate_join(["S1", "S2"], _good_panel())


# --- failure cases ------------------------------------------------------------


def test_out_of_range_genotype_rejected() -> None:
    bad = _good_genotypes()
    bad.loc[0, "S1"] = 3  # dosage 3 is impossible for a diploid biallelic site
    with pytest.raises(SchemaError):
        validate_genotypes(bad, ["S1", "S2"])


def test_wrong_genotype_dtype_rejected() -> None:
    bad = pd.DataFrame({"S1": ["0", "1", "x"], "S2": ["0", "0", "0"]})  # strings, not ints
    with pytest.raises(SchemaError):
        validate_genotypes(bad, ["S1", "S2"])


def test_broken_join_key_rejected() -> None:
    # A genotyped sample missing from the panel would be silently dropped by a join.
    with pytest.raises(SchemaError, match="absent from the panel"):
        validate_join(["S1", "S2", "GHOST"], _good_panel())


def test_unexpected_null_superpop_rejected() -> None:
    bad = _good_panel()
    bad.loc[1, "super_pop"] = None
    with pytest.raises(SchemaError):
        validate_panel(bad)


def test_illegal_superpop_value_rejected() -> None:
    bad = _good_panel()
    bad.loc[0, "super_pop"] = "XXX"
    with pytest.raises(SchemaError):
        validate_panel(bad)


def test_illegal_chromosome_rejected() -> None:
    bad = _good_meta()
    bad.loc[0, "_chrom"] = "chr99"
    with pytest.raises(SchemaError):
        validate_variant_metadata(bad)


def test_illegal_allele_character_rejected() -> None:
    bad = _good_meta()
    bad.loc[0, "_ref"] = "Z"  # not a nucleotide
    with pytest.raises(SchemaError):
        validate_variant_metadata(bad)


def test_non_positive_position_rejected() -> None:
    bad = _good_meta()
    bad.loc[0, "_pos"] = 0
    with pytest.raises(SchemaError):
        validate_variant_metadata(bad)


def test_duplicate_sample_in_panel_rejected() -> None:
    bad = _good_panel()
    bad.loc[2, "sample"] = "S1"  # duplicate ID breaks the uniqueness contract
    with pytest.raises(SchemaError):
        validate_panel(bad)
