"""Scaling benchmarks for the processing stage.

Runs the real per-variant scan (``popgen.process._variant_stats_partition``) over
synthetic genotype matrices and sweeps two axes: data size at fixed workers (wall time
grows with the data, peak RSS stays roughly flat because Dask streams one partition at
a time), and worker count at fixed data size (wall time drops as threads are added).

Usage:
    python benchmarks/run_benchmarks.py
    python benchmarks/run_benchmarks.py --samples 2504 --sizes 100000,200000,400000
"""

from __future__ import annotations

import argparse
import shutil
import threading
import time
from pathlib import Path

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import psutil

from popgen.process import _variant_stats_partition

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRATCH = REPO_ROOT / "data" / "benchmarks"


def generate_dataset(
    out_dir: Path, n_variants: int, n_samples: int, chunk_size: int, seed: int
) -> tuple[list[str], float]:
    """Write a synthetic genotype dataset (variants x samples) as Parquet parts."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    samples = [f"S{i:05d}" for i in range(n_samples)]

    written = 0
    part = 0
    while written < n_variants:
        rows = min(chunk_size, n_variants - written)
        # dosages in {-1,0,1,2}; ~2% missing to mirror real data
        block = rng.integers(0, 3, size=(rows, n_samples), dtype="int8")
        miss = rng.random((rows, n_samples)) < 0.02
        block[miss] = -1
        frame = pd.DataFrame(block, columns=samples)
        frame.insert(0, "_variant_id", [f"v{written + i}" for i in range(rows)])
        frame.insert(1, "_chrom", "22")
        frame.insert(2, "_pos", np.arange(written, written + rows, dtype="int64"))
        frame.insert(3, "_is_snp", True)
        frame.to_parquet(out_dir / f"part-{part:05d}.parquet", engine="pyarrow", index=False)
        written += rows
        part += 1

    logical_mb = n_variants * n_samples / (1024 * 1024)  # int8 -> 1 byte/genotype
    return samples, logical_mb


class _PeakRSS:
    """Sample process RSS in a background thread and record the peak (MB)."""

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._proc = psutil.Process()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss / (1024 * 1024)
            self.peak = max(self.peak, rss)
            time.sleep(self.interval)

    def __enter__(self) -> _PeakRSS:
        self.peak = self._proc.memory_info().rss / (1024 * 1024)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def run_scan(genotypes_dir: Path, samples: list[str], n_workers: int) -> tuple[float, float, int]:
    """Run the real per-variant stats scan; return (elapsed_s, peak_rss_mb, n_variants)."""
    ddf = dd.read_parquet(str(genotypes_dir / "part-*.parquet"))
    stats_ddf = ddf.map_partitions(
        _variant_stats_partition,
        samples,
        meta={
            "_variant_id": "object",
            "_chrom": "object",
            "_pos": "int64",
            "_is_snp": "bool",
            "n_called": "int64",
            "n_missing": "int64",
            "missingness": "float64",
            "alt_af": "float64",
            "maf": "float64",
        },
    )
    with _PeakRSS() as peak:
        start = time.perf_counter()
        with dask.config.set(scheduler="threads", num_workers=n_workers):
            result = stats_ddf.compute()
        elapsed = time.perf_counter() - start
    return elapsed, peak.peak, len(result)


def _fmt_size(logical_mb: float) -> str:
    return f"{logical_mb / 1024:.2f} GB" if logical_mb >= 1024 else f"{logical_mb:.0f} MB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument(
        "--sizes",
        type=str,
        default="50000,100000,200000,400000",
        help="comma-separated variant counts for the data-size sweep",
    )
    ap.add_argument(
        "--workers",
        type=str,
        default="1,2,4,8",
        help="comma-separated worker counts for the core sweep",
    )
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "results.md")
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    worker_counts = [int(w) for w in args.workers.split(",")]
    n_cores = psutil.cpu_count(logical=True)
    print(f"host cores={n_cores}, samples={args.samples}, chunk_size={args.chunk_size}")

    # --- data-size sweep (fixed workers=4) ---
    fixed_workers = 4
    size_rows = []
    largest_dir: Path | None = None
    largest_samples: list[str] = []
    for n_variants in sizes:
        d = args.scratch / f"n{n_variants}"
        samples, logical_mb = generate_dataset(
            d, n_variants, args.samples, args.chunk_size, args.seed
        )
        elapsed, peak_mb, _n = run_scan(d, samples, fixed_workers)
        throughput = (n_variants * args.samples) / elapsed / 1e6  # M genotypes/s
        size_rows.append((n_variants, logical_mb, elapsed, peak_mb, throughput))
        print(
            f"  size={n_variants:>7} logical={_fmt_size(logical_mb):>8} "
            f"t={elapsed:6.2f}s peakRSS={peak_mb:6.0f}MB thr={throughput:5.1f}M gt/s"
        )
        largest_dir, largest_samples = d, samples

    # --- worker sweep (fixed = largest dataset) ---
    assert largest_dir is not None
    worker_rows = []
    base_time = None
    for w in worker_counts:
        elapsed, peak_mb, _ = run_scan(largest_dir, largest_samples, w)
        if base_time is None:
            base_time = elapsed
        worker_rows.append((w, elapsed, base_time / elapsed))
        print(f"  workers={w} t={elapsed:6.2f}s speedup={base_time / elapsed:4.2f}x")

    _write_report(args.out, args, n_cores, sizes, size_rows, worker_rows, fixed_workers)
    print(f"\nwrote {args.out}")
    # clean up generated data (can be large)
    shutil.rmtree(args.scratch, ignore_errors=True)


def _write_report(
    out: Path,
    args: argparse.Namespace,
    n_cores: int,
    sizes: list[int],
    size_rows: list,
    worker_rows: list,
    fixed_workers: int,
) -> None:
    peak_flat = max(r[3] for r in size_rows) / max(min(r[3] for r in size_rows), 1e-9)
    largest = sizes[-1]
    lines = [
        "# Benchmark results",
        "",
        "Out-of-core per-variant statistics scan "
        "(`popgen.process._variant_stats_partition` via Dask).",
        "",
        f"- Host logical cores: **{n_cores}**",
        f"- Samples per variant: **{args.samples}**",
        f"- Partition (chunk) size: **{args.chunk_size}** variants",
        "",
        f"## Scaling with data size (workers = {fixed_workers})",
        "",
        "| Variants | Logical size | Wall time (s) | Peak RSS (MB) | Throughput (M genotypes/s) |",
        "|---------:|-------------:|--------------:|--------------:|---------------------------:|",
    ]
    for n_variants, logical_mb, elapsed, peak_mb, thr in size_rows:
        lines.append(
            f"| {n_variants:,} | {_fmt_size(logical_mb)} | {elapsed:.2f} | "
            f"{peak_mb:.0f} | {thr:.1f} |"
        )
    lines += [
        "",
        f"The dataset grows {sizes[-1] // sizes[0]}x "
        f"({_fmt_size(size_rows[0][1])} -> {_fmt_size(size_rows[-1][1])}) but peak RSS stays "
        f"roughly flat (max/min ratio ≈ {peak_flat:.2f}): memory is bounded by the partition "
        "size, not the total, so the same code handles the full multi-GB call set that won't "
        "fit in RAM.",
        "",
        f"## Scaling with worker count (variants = {largest:,})",
        "",
        "| Workers | Wall time (s) | Speedup vs 1 worker |",
        "|--------:|--------------:|--------------------:|",
    ]
    for w, elapsed, speedup in worker_rows:
        lines.append(f"| {w} | {elapsed:.2f} | {speedup:.2f}x |")
    lines += [
        "",
        "More worker threads cut wall time on the same data, so the scan does parallelize "
        "across cores (with the usual diminishing returns once it's I/O- or contention-bound).",
        "",
        "_Regenerate with_ `python benchmarks/run_benchmarks.py` _(or_ `make benchmark`_)._",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
