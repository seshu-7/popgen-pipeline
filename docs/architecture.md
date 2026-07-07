# Architecture & design decisions

`popgen` turns a pinned slice of the [1000 Genomes Project](https://www.internationalgenome.org/)
Phase 3 call set into a trained super-population classifier and a serving API, in a
single reproducible run. This document covers the pipeline shape, the data at each
stage, the design trade-offs, and the known limitations.

## Pipeline

```mermaid
flowchart LR
    subgraph SRC["Sources (pinned in config)"]
        A["1000G VCFs · chr 1,6,8,14,22<br/>bgzipped · streamed"]
        P["sample panel TSV<br/>sample → super_pop"]
    end

    A --> I["ingest<br/>stdlib VCF parser<br/>dosage ∈ {-1,0,1,2}"]
    P --> I
    I --> G[("chunked Parquet<br/>genotype parts")]
    G --> V["validate<br/>Pandera schemas<br/>+ failure tests"]
    V --> PR["process · Dask<br/>per-variant stats<br/>MAF / missingness filter<br/>out-of-core scan"]
    PR --> M[("feature matrix<br/>samples × SNPs")]
    M --> AN["analyze<br/>StandardScaler → PCA → LogReg<br/>seeded · held-out metrics"]
    AN --> ART[("model.joblib<br/>metrics.json<br/>pca_coords")]
    ART --> S["serve · FastAPI<br/>/predict · /metadata<br/>PCA dashboard"]

    subgraph SPINE["Reproducibility spine"]
        C["config.yaml — single source of truth"]
        L["uv.lock"]
        CI["GitHub Actions — ruff · mypy · pytest"]
        DK["Dockerfile"]
    end

    C -. drives .-> I
    C -. drives .-> V
    C -. drives .-> PR
    C -. drives .-> AN
    C -. drives .-> S
```

The Mermaid source is committed at [`architecture.mmd`](architecture.mmd) and a
rendered [`architecture.png`](architecture.png) is included; GitHub also renders the
block above inline.

Orchestration is expressed as a [Snakemake](../workflow/Snakefile) DAG whose rules
(`ingest → validate → process → analyze`) shell out to the same `popgen` CLI
subcommands the package installs, so the DAG and the one-shot `popgen run` execute the
same code.

## Data at each stage

| Stage | Input | Output | Shape (default 5-chromosome slice) |
|-------|-------|--------|------------------------------|
| ingest | streamed `.vcf.gz` × 5 + panel TSV | chunked genotype Parquet (`_meta` cols + one int8 column per sample) | 50,000 variants × 2,504 samples |
| validate | genotype Parquet + panel | pass/raise (Pandera) | — |
| process | genotype Parquet | `variant_stats.parquet`, `feature_matrix.parquet` | ~3,271 biallelic SNPs kept |
| analyze | feature matrix | `model.joblib`, `metrics.json`, `pca_coords.parquet` | 100 PCs → 5-class classifier |
| serve | model artifact | FastAPI JSON + SVG dashboard | — |

Genotypes are encoded as **alternate-allele dosage** in `{0, 1, 2}` with `-1` for
missing. Missing genotypes are mean-imputed (expected dosage `2·AF`) only when the
final feature matrix is assembled, after MAF/missingness filtering.

## Design decisions & trade-offs

**Dask, not Spark.** Dask is pure Python, installs from a wheel with no JVM, and its
`map_partitions` maps cleanly onto the per-variant scan over Parquet partitions. Spark
would add a JVM and cluster config for nothing at this scale. At real cluster scale
Spark is the better tool; the [benchmark](../benchmarks/results.md) shows the Dask path
staying flat on memory as the data grows.

**Snakemake for orchestration.** It's the workflow engine bioinformatics people already
use, and declaring file inputs/outputs gets you incremental re-runs for free. Each rule
just calls the `popgen` CLI, so nothing is duplicated between the DAG and the library.
Prefect or Dagster would work too; Snakemake fits the domain better.

**YAML + Pydantic, not Hydra.** A single `config.yaml` should obviously reproduce the
run. Hydra's config-group composition and working-directory handling get in the way of
that. Pydantic gives typed, range-checked config that fails fast, with very little
framework to learn. See [`config.py`](../src/popgen/config.py).

**Hand-written VCF parser, not pysam/cyvcf2.** Those need htslib, which is a hassle on
Windows and slow in CI. `gzip` reads BGZF `.vcf.gz` fine for a sequential scan, and
doing the parse by hand keeps the format handling (headers, `FORMAT:GT`, phased/unphased,
multiallelic, missing, symbolic alleles like `<CN0>`) in plain sight and easy to test.
The cost is no tabix/random-access region seek, which is fine here since we read a sorted
prefix and stop.

**Streaming ingest.** The per-chromosome VCFs are hundreds of MB. We open the HTTP gzip
stream, decompress on the fly, and stop after `max_variants`, so only the leading few MB
of each file crosses the wire. The raw VCF is never saved; the parsed Parquet slice is
the cache. That keeps the real download reproducible without committing large data.

**Determinism.** One config seed feeds `random`/NumPy and every scikit-learn estimator's
`random_state`, and PCA uses the `full` SVD solver. Per-variant stats are computed within
a single partition, so there's no cross-partition float reduction to reorder and the
numbers don't move with worker count (`test_stats_invariant_to_chunk_size`).

**Fixture vs. real data.** Tests and CI use the small synthetic fixture in
`data/fixtures/`. It looks like a real VCF and has real population structure baked in, so
the validation-failure and classifier tests mean something, but CI never touches the
network.

## Out-of-core mechanics

1. Ingest writes genotypes as `part-*.parquet`, one file per `chunk_size` variants.
2. `process` reads them as a Dask DataFrame (one partition per file) and
   `map_partitions` the per-variant stats kernel, so the full variant × sample matrix
   is never materialized.
3. Filtering to biallelic SNPs above the MAF / below the missingness thresholds
   prunes the variant set; only the surviving `samples × kept-SNPs` matrix is
   collected into memory for the ML step. In the full 1000 Genomes case the scanned
   matrix is tens of GB while the pruned matrix is small.

## Known limitations & future work

- **Leading slices, not whole genome.** The default run pools the leading ~10k variants
  of chromosomes 1, 6, 8, 14, 22 (~3.3k common SNPs after filtering). Held-out accuracy
  is ~0.93. Most of the remaining error is AMR being called EUR, which fits the biology:
  admixed American samples really do sit between the reference clusters. More chromosomes
  (the config takes a list), a higher `max_variants`, and LD pruning would push it toward
  whole-genome PCA levels.
- **No tabix region seek.** Ingest streams a sorted prefix; true random-access region
  extraction would need htslib/tabix.
- **Threaded Dask scheduler.** Demonstrated on a single host; the same graph runs on a
  `distributed` cluster unchanged, but that path is not exercised here.
- **Serving loads artifacts at startup.** Fine for a single model; a registry/versioning
  layer would be needed for multiple models or hot-reload.
