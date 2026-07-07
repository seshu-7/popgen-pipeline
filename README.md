# popgen-pipeline

Guess which of the five 1000 Genomes super-populations a person belongs to, from
their genotypes alone. The pipeline pulls variant data straight from the public
1000 Genomes archive, validates it, builds a genotype matrix out-of-core with Dask,
runs PCA plus a classifier, and serves the model behind a small FastAPI app. One
config file drives the whole thing and one command reproduces it.

[![CI](https://github.com/seshadri-kamini/popgen-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/seshadri-kamini/popgen-pipeline/actions/workflows/ci.yml)
![coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

I wrote this as a realistic example of a reproducible research pipeline: the kind of
thing you'd actually hand to a lab and expect them to re-run six months later. The
data is real (1000 Genomes Phase 3, GRCh37), the VCF parsing deals with the messy
bits, and the accuracy numbers are what they are rather than what looks good in a
README.

> Clone/badge URLs use the slug `seshadri-kamini/popgen-pipeline`; change it to your own.

## Reproduce it

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) (`pip install uv`), and a
network connection (the run streams slices of five chromosomes from the EBI mirror,
so give it 3-5 minutes depending on your link).

```bash
git clone https://github.com/seshadri-kamini/popgen-pipeline.git
cd popgen-pipeline
make setup     # uv sync --frozen: builds the locked environment
make run       # ingest -> validate -> process -> analyze
```

On Windows (or anywhere without `make`) the two steps are just:

```bash
uv sync --frozen --extra dev
uv run popgen run --config config/config.yaml
```

Don't want to wait on downloads? `make run-fixture` runs the whole pipeline against a
tiny bundled dataset with no network, and `config/quick.yaml` is a one-chromosome
config that finishes in a minute or two (accuracy drops to ~0.80). Or run it in Docker:

```bash
docker build -t popgen-pipeline .
docker run --rm popgen-pipeline           # fixture run, offline
```

A run prints a JSON summary and writes the model, metrics, and PCA coordinates under
`data/artifacts/`. It's deterministic: run it twice and the metrics match to the bit.

## How it fits together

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
        L["uv.lock"]; CI["GitHub Actions"]; DK["Dockerfile"]
    end
    C -. drives .-> I
    C -. drives .-> PR
    C -. drives .-> AN
    C -. drives .-> S
```

| Stage | Command | What happens |
|-------|---------|--------------|
| ingest | `popgen ingest` | Streams the per-chromosome `.vcf.gz` files and the sample panel, parses the VCF (headers, `FORMAT:GT`, phased/unphased, multiallelic, missing calls, symbolic alleles) into alt-allele dosages, writes chunked Parquet. |
| validate | `popgen validate` | Pandera schemas check dtypes, chromosome/allele vocabularies, the genotype encoding, panel categories, and that every genotyped sample joins to the panel. |
| process | `popgen process` | Dask scans the Parquet partitions for per-variant allele frequency and missingness, filters to common biallelic SNPs, and assembles the imputed `samples × SNPs` matrix. |
| analyze | `popgen analyze` | Seeded `StandardScaler → PCA → multinomial LogisticRegression`, stratified 75/25 split, reports accuracy + confusion matrix, saves the pipeline. |
| serve | `popgen serve` | FastAPI app that returns predictions and renders a PCA scatter of the sample set. |

## Results

The default config pools the leading ~10k variants of chromosomes 1, 6, 8, 14 and 22.
After filtering that leaves **3,271 common SNPs** across all **2,504 samples**, projected
to 100 principal components. On a held-out 25% split:

- **accuracy ≈ 0.93**, macro-F1 ≈ 0.92

AFR and EAS are almost perfectly separable. Most of the remaining error is AMR getting
called EUR, which is what you'd expect: the admixed American samples sit between the
reference clusters, and no amount of feature engineering makes a single label fit them
cleanly. Pooling more chromosomes narrows the gap; a single region lands around 0.85.

![PCA of the 1000 Genomes slice](docs/pca.svg)

## Scaling

`process` runs the per-variant scan on Dask partitions, so it never holds the full
genotype matrix in memory. The benchmark
([`benchmarks/results.md`](benchmarks/results.md), `make benchmark`) runs the actual
production kernel over synthetic matrices of growing size:

| Variants | Logical size | Wall time (s) | Peak RSS (MB) |
|---------:|-------------:|--------------:|--------------:|
| 50,000 | 48 MB | 0.41 | 398 |
| 100,000 | 95 MB | 0.70 | 482 |
| 200,000 | 191 MB | 1.60 | 501 |
| 400,000 | 381 MB | 2.63 | 555 |

The data grows 8× but peak memory barely moves. That flat memory line is the whole
point of doing it out-of-core: it's bounded by partition size, not dataset size, so the
same code handles the full call set (tens of GB) that wouldn't fit in RAM. The worker
sweep in the same file shows roughly 2.5× throughput going from 1 to 8 threads.

## Tests and checks

```bash
make test        # pytest + coverage, fixture only, no network (floor 80%, currently ~90%)
make lint        # ruff check + format
make typecheck   # mypy on the package
make dag         # dry-run the Snakemake DAG
```

The suite (47 tests) covers the VCF parser and its edge cases, validation in both
directions (including corrupted frames that *should* be rejected: bad dtype,
out-of-range genotype, broken join key, illegal chromosome/allele), the Dask stats math
and its invariance to chunk boundaries, the seeded model and its round-trip, the full
pipeline, the CLI, and the API. CI runs lint, types, and tests on 3.11 and 3.12 against
the fixture, so it never depends on a download.

**Serving example:**

```bash
make serve
curl -s http://127.0.0.1:8000/predict/HG00403 | jq
```
```json
{
  "sample_id": "HG00403",
  "predicted_super_pop": "EAS",
  "probabilities": { "AFR": 0.0, "AMR": 0.0, "EAS": 1.0, "EUR": 0.0, "SAS": 0.0 },
  "actual_super_pop": "EAS"
}
```

Also on the app: `/health`, `/metadata`, `/samples`, `POST /predict` (by `sample_id` or a
raw `features` vector), `/` for the PCA dashboard, and `/docs` for the OpenAPI page.

## Configuration

Everything lives in [`config/config.yaml`](config/config.yaml). The things you'll most
likely change:

- `data.regions` and `data.max_variants` — which chromosomes/regions to pull and how many
  variants each. It's a list, so adding a chromosome is one entry.
- `process.maf_threshold`, `process.max_missingness`, `process.chunk_size` — SNP filtering
  and partition size.
- `analyze.n_components`, `analyze.test_size`, `analyze.classifier.*` — the model.
- `compute.n_workers` — Dask threads. `seed` — everything stochastic hangs off this.

`config/fixture.yaml` and `config/quick.yaml` are the same schema pointed at smaller data.
Run any of them with `popgen run --config <path>` or `make run CONFIG=<path>`.

## Data and licensing

Source is 1000 Genomes Phase 3 (release `20130502`, GRCh37). The per-chromosome genotype
VCFs and the `integrated_call_samples_v3.20130502.ALL.panel` file are fetched at run time
from the public EBI mirror; the exact URLs are pinned in the config. The data is
open-access.

Nothing large is committed. The raw VCFs are streamed and never written to disk (only the
parsed Parquet slice is kept), and the derived artifacts are git-ignored. The only tracked
data is `data/fixtures/`, a small synthetic dataset generated by
[`generate_fixture.py`](data/fixtures/generate_fixture.py) — it mimics the real format and
carries real population structure so the tests are meaningful, but contains no actual
1000 Genomes genotypes. Code is [MIT](LICENSE).

## Notes and next steps

- Accuracy is capped by using leading slices of a handful of chromosomes rather than the
  whole genome. LD pruning and more regions would help; I kept it bounded so the run
  finishes in a few minutes.
- Ingest streams a sorted prefix and stops early, so there's no tabix/random-access region
  seek. Fine for this, would need htslib otherwise.
- The Dask work runs on a threaded scheduler on one host. The same graph runs on a
  `distributed` cluster unchanged, but I haven't wired that up here.

Design decisions and trade-offs (Dask vs Spark, the hand-written parser, YAML+Pydantic over
Hydra, how determinism is guaranteed) are written up in
[docs/architecture.md](docs/architecture.md).
