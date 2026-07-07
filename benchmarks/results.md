# Benchmark results

Out-of-core per-variant statistics scan (`popgen.process._variant_stats_partition` via Dask).

- Host logical cores: **12**
- Samples per variant: **1000**
- Partition (chunk) size: **5000** variants

## Scaling with data size (workers = 4)

| Variants | Logical size | Wall time (s) | Peak RSS (MB) | Throughput (M genotypes/s) |
|---------:|-------------:|--------------:|--------------:|---------------------------:|
| 50,000 | 48 MB | 0.41 | 398 | 122.7 |
| 100,000 | 95 MB | 0.70 | 482 | 143.5 |
| 200,000 | 191 MB | 1.60 | 501 | 124.8 |
| 400,000 | 381 MB | 2.63 | 555 | 152.3 |

The dataset grows 8x (48 MB -> 381 MB) but peak RSS stays roughly flat (max/min ratio ≈ 1.40): memory is bounded by the partition size, not the total, so the same code handles the full multi-GB call set that won't fit in RAM.

## Scaling with worker count (variants = 400,000)

| Workers | Wall time (s) | Speedup vs 1 worker |
|--------:|--------------:|--------------------:|
| 1 | 4.92 | 1.00x |
| 2 | 3.19 | 1.54x |
| 4 | 2.29 | 2.15x |
| 8 | 1.97 | 2.50x |

More worker threads cut wall time on the same data, so the scan does parallelize across cores (with the usual diminishing returns once it's I/O- or contention-bound).

_Regenerate with_ `python benchmarks/run_benchmarks.py` _(or_ `make benchmark`_)._
