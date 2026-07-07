"""Out-of-core feature engineering with Dask.

The genotype matrix is stored as chunked Parquet (one Dask partition per file). The
work is:

1. Scan each partition for per-variant stats (call rate, missingness, alt-allele
   frequency, MAF) as a partition-wise map, so the full variant x sample matrix is
   never in memory at once. On the full call set that matrix is much larger than RAM;
   the same code handles it because Dask streams the partitions (see ``benchmarks/``).
2. Keep biallelic SNPs that pass the MAF and missingness thresholds.
3. Build the reduced ``sample x variant`` matrix from the survivors, mean-imputing
   missing calls.

Per-variant stats are computed within one partition row, so there's no cross-partition
float reduction and the result doesn't depend on worker count.
"""

from __future__ import annotations

from dataclasses import dataclass

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd

from popgen.config import PopgenConfig
from popgen.ingest import load_samples, parse_panel
from popgen.utils import ensure_dir, get_logger

logger = get_logger(__name__)

_STATS_META = {
    "_variant_id": "object",
    "_chrom": "object",
    "_pos": "int64",
    "_is_snp": "bool",
    "n_called": "int64",
    "n_missing": "int64",
    "missingness": "float64",
    "alt_af": "float64",
    "maf": "float64",
}


@dataclass(frozen=True)
class ProcessResult:
    n_variants_total: int
    n_variants_kept: int
    n_samples: int
    feature_matrix_path: str
    variant_stats_path: str


def _variant_stats_partition(pdf: pd.DataFrame, samples: list[str]) -> pd.DataFrame:
    """Per-variant statistics for one partition (row = variant). Pure/vectorized."""
    mat = pdf[samples].to_numpy()  # (n_variants, n_samples), dtype int8, -1 = missing
    called_mask = mat >= 0
    n_called = called_mask.sum(axis=1)
    n_samples = mat.shape[1]
    n_missing = n_samples - n_called
    alt_count = np.where(called_mask, mat, 0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        alt_af = np.where(n_called > 0, alt_count / (2 * n_called), np.nan)
    maf = np.minimum(alt_af, 1.0 - alt_af)
    return pd.DataFrame(
        {
            "_variant_id": pdf["_variant_id"].to_numpy(),
            "_chrom": pdf["_chrom"].to_numpy(),
            "_pos": pdf["_pos"].to_numpy().astype("int64"),
            "_is_snp": pdf["_is_snp"].to_numpy().astype(bool),
            "n_called": n_called.astype("int64"),
            "n_missing": n_missing.astype("int64"),
            "missingness": (n_missing / n_samples).astype("float64"),
            "alt_af": alt_af.astype("float64"),
            "maf": maf.astype("float64"),
        }
    )


def compute_variant_stats(cfg: PopgenConfig, samples: list[str]) -> pd.DataFrame:
    """Out-of-core scan producing a per-variant stats table with a ``keep`` flag."""
    ddf = dd.read_parquet(str(cfg.genotypes_dir / "part-*.parquet"))
    logger.info("dask scan: %d partitions, %d workers", ddf.npartitions, cfg.compute.n_workers)

    stats_ddf = ddf.map_partitions(_variant_stats_partition, samples, meta=_STATS_META)
    with dask.config.set(scheduler="threads", num_workers=cfg.compute.n_workers):
        stats = stats_ddf.compute()

    stats = stats.reset_index(drop=True)
    stats["keep"] = (
        stats["_is_snp"]
        & (stats["missingness"] <= cfg.process.max_missingness)
        & (stats["maf"] >= cfg.process.maf_threshold)
    )
    return stats


def _assemble_feature_matrix(
    cfg: PopgenConfig, samples: list[str], stats: pd.DataFrame
) -> pd.DataFrame:
    """Build the ``sample x variant`` imputed feature matrix for kept variants."""
    kept = stats.loc[stats["keep"]].sort_values(["_chrom", "_pos"]).reset_index(drop=True)
    kept_ids = kept["_variant_id"].tolist()
    if not kept_ids:
        raise RuntimeError(
            "no variants survived filtering; loosen maf_threshold/max_missingness in config"
        )
    af_by_id = dict(zip(kept["_variant_id"], kept["alt_af"], strict=True))

    ddf = dd.read_parquet(str(cfg.genotypes_dir / "part-*.parquet"))
    kept_set = set(kept_ids)
    selected = ddf[ddf["_variant_id"].isin(kept_set)]
    with dask.config.set(scheduler="threads", num_workers=cfg.compute.n_workers):
        sub = selected.compute()
    sub = sub.set_index("_variant_id").loc[kept_ids]  # deterministic variant order

    geno = sub[samples].to_numpy().astype("float32")  # (n_kept, n_samples)
    af = np.array([af_by_id[v] for v in kept_ids], dtype="float32")
    missing = geno < 0
    # mean-impute missing genotypes with the variant's expected dosage (2 * alt_af)
    impute_vals = (2.0 * af).astype("float32")
    geno = np.where(missing, impute_vals[:, None], geno)

    matrix = pd.DataFrame(geno.T, index=samples, columns=kept_ids)  # samples x variants
    matrix.index.name = "sample"
    return matrix


def process(cfg: PopgenConfig) -> ProcessResult:
    """Run the out-of-core processing stage and persist artifacts."""
    ensure_dir(cfg.processed_dir)
    samples = load_samples(cfg)

    stats = compute_variant_stats(cfg, samples)
    stats.to_parquet(cfg.variant_stats_path, engine="pyarrow", index=False)
    n_kept = int(stats["keep"].sum())
    logger.info(
        "variant stats: %d total, %d kept (biallelic SNP, MAF>=%.3f, miss<=%.3f)",
        len(stats),
        n_kept,
        cfg.process.maf_threshold,
        cfg.process.max_missingness,
    )

    matrix = _assemble_feature_matrix(cfg, samples, stats)

    # Attach population labels via a clean join on sample ID.
    panel = parse_panel(cfg.panel_path)[["sample", "pop", "super_pop"]]
    out = matrix.reset_index().merge(panel, on="sample", how="left")
    if out["super_pop"].isna().any():
        raise RuntimeError("some samples failed to join to the panel; run validate first")
    out.to_parquet(cfg.feature_matrix_path, engine="pyarrow", index=False)
    logger.info(
        "feature matrix: %d samples x %d variants -> %s",
        matrix.shape[0],
        matrix.shape[1],
        cfg.feature_matrix_path.name,
    )

    return ProcessResult(
        n_variants_total=len(stats),
        n_variants_kept=n_kept,
        n_samples=len(samples),
        feature_matrix_path=str(cfg.feature_matrix_path),
        variant_stats_path=str(cfg.variant_stats_path),
    )


def load_feature_matrix(cfg: PopgenConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed feature matrix, returning ``(X, meta)``.

    ``X`` is the numeric ``sample x variant`` matrix (index = sample ID); ``meta``
    holds the aligned ``sample, pop, super_pop`` label columns.
    """
    df = pd.read_parquet(cfg.feature_matrix_path)
    label_cols = ["sample", "pop", "super_pop"]
    meta = df[label_cols].copy()
    x = df.drop(columns=label_cols).set_index(meta["sample"])
    x.index.name = "sample"
    return x, meta
