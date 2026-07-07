"""Download and parse the 1000 Genomes VCF + sample panel.

Parsing is done with the standard library (``gzip`` reads BGZF ``.vcf.gz`` fine for a
sequential scan) instead of pysam/cyvcf2, which drag in htslib and are a pain on
Windows and CI. The parser handles the parts that actually come up in real files:
gzip streaming, the ``##``/``#CHROM`` header split, pulling ``GT`` out of a
``GT:DP:...`` FORMAT field, phased and unphased calls, missing genotypes, and
multiallelic/indel/symbolic sites (flagged, not dropped, so ``process`` can filter to
biallelic SNPs later).

Output is alt-allele dosage in ``{-1, 0, 1, 2}`` written as chunked Parquet (one file
per ``chunk_size`` variants).
"""

from __future__ import annotations

import gzip
import io
import json
import re
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd

from popgen.config import PopgenConfig, RegionConfig
from popgen.utils import ensure_dir, get_logger

logger = get_logger(__name__)

_ALLELE_SPLIT = re.compile(r"[/|]")
_META_COLS = ["_variant_id", "_chrom", "_pos", "_ref", "_alt", "_is_snp"]

# Fast lookup for the common diploid GT tokens; the slow path (below) fills in
# anything exotic (multiallelic dosages, half-calls) on demand.
_GT_DOSAGE: dict[str, int] = {
    "0|0": 0,
    "0/0": 0,
    "0|1": 1,
    "0/1": 1,
    "1|0": 1,
    "1/0": 1,
    "1|1": 2,
    "1/1": 2,
    ".|.": -1,
    "./.": -1,
    ".": -1,
    "": -1,
}


@dataclass(frozen=True)
class IngestResult:
    """Paths and counts produced by :func:`ingest`."""

    genotypes_dir: Path
    samples_path: Path
    panel_path: Path
    n_variants: int
    n_samples: int
    n_parts: int


def download_file(url: str, dest: Path, *, overwrite: bool = False) -> Path:
    """Stream ``url`` to ``dest``. Skips the download if ``dest`` already exists."""
    ensure_dir(dest.parent)
    if dest.exists() and not overwrite:
        logger.info("cached, skipping download: %s", dest.name)
        return dest
    logger.info("downloading %s -> %s", url, dest.name)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        while chunk := resp.read(1 << 16):
            out.write(chunk)
    tmp.replace(dest)
    return dest


def parse_panel(path: Path) -> pd.DataFrame:
    """Parse the 1000 Genomes sample panel (TSV) into a tidy DataFrame.

    Columns: ``sample, pop, super_pop, gender``. The real file has trailing empty
    columns and a trailing tab on the header, which we tolerate.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    keep = [c for c in ("sample", "pop", "super_pop", "gender") if c in df.columns]
    df = df[keep].copy()
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip()
    df = df.dropna(subset=["sample"]).reset_index(drop=True)
    return df


def _gt_to_dosage(token: str) -> int:
    """Map a raw ``GT`` token to alternate-allele dosage in ``{-1, 0, 1, 2}``."""
    cached = _GT_DOSAGE.get(token)
    if cached is not None:
        return cached
    alleles = _ALLELE_SPLIT.split(token)
    if any(a == "." or a == "" for a in alleles):
        _GT_DOSAGE[token] = -1
        return -1
    try:
        dosage = sum(1 for a in alleles if int(a) > 0)
    except ValueError:
        dosage = -1
    _GT_DOSAGE[token] = dosage
    return dosage


def _open_text(path: Path) -> IO[str]:
    """Open a possibly-gzipped local VCF as a text stream."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


@contextmanager
def open_vcf(region: RegionConfig, raw_dir: Path) -> Iterator[IO[str]]:
    """Yield a text handle for a region VCF, preferring a local file over the network.

    If ``raw_dir/region.filename`` exists (a fixture or a previously cached file) it
    is parsed from disk. Otherwise the remote ``region.url`` is *streamed*: the HTTP
    response is decompressed on the fly and parsing stops early (see
    :func:`iter_vcf`), so for a bounded region we transfer only the leading portion
    of the file rather than the whole multi-hundred-MB archive. The raw VCF is never
    written to disk — the parsed Parquet slice is the cache.
    """
    local = raw_dir / region.filename
    if local.exists():
        logger.info("parsing local VCF: %s", local.name)
        handle = _open_text(local)
        try:
            yield handle
        finally:
            handle.close()
        return

    logger.info("streaming VCF (bounded): %s", region.url)
    resp = urllib.request.urlopen(region.url)
    gz = gzip.GzipFile(fileobj=resp)
    text = io.TextIOWrapper(gz, encoding="utf-8", newline="")
    try:
        yield text
    finally:
        text.close()
        gz.close()
        resp.close()


def iter_vcf(
    handle: IO[str],
    region: RegionConfig,
    max_variants: int,
) -> Iterator[tuple[list[str], dict[str, object], list[int]]]:
    """Yield ``(samples, metadata, dosages)`` for each variant in the region.

    ``samples`` (the header sample list) is identical for every yielded record and
    is included so the caller can capture it on the first record without a second
    pass. Iteration stops after ``max_variants`` records or once ``region.end`` is
    passed (the VCF is position-sorted), whichever comes first.
    """
    samples: list[str] = []
    gt_field_index = 0
    emitted = 0

    for line in handle:
        if line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            header = line.rstrip("\n").split("\t")
            samples = header[9:]
            if not samples:
                raise ValueError("VCF header has no sample columns")
            continue
        if not samples:
            raise ValueError("encountered a data line before the #CHROM header")

        fields = line.rstrip("\n").split("\t")
        if len(fields) < 10:
            continue  # malformed / truncated line: skip defensively

        chrom, pos_s, vid, ref, alt = fields[0], fields[1], fields[2], fields[3], fields[4]
        try:
            pos = int(pos_s)
        except ValueError:
            continue
        if pos < region.start:
            continue
        if pos > region.end:
            break

        fmt = fields[8].split(":")
        gt_field_index = fmt.index("GT") if "GT" in fmt else 0

        dosages = [
            _gt_to_dosage(g.partition(":")[0] if gt_field_index == 0 else _nth(g, gt_field_index))
            for g in fields[9:]
        ]

        is_snp = len(ref) == 1 and len(alt) == 1 and "," not in alt and ref != alt
        if vid in (".", ""):
            vid = f"{chrom}:{pos}:{ref}:{alt}"
        metadata: dict[str, object] = {
            "_variant_id": vid,
            "_chrom": chrom,
            "_pos": pos,
            "_ref": ref,
            "_alt": alt,
            "_is_snp": bool(is_snp),
        }
        yield samples, metadata, dosages
        emitted += 1
        if emitted >= max_variants:
            break


def _nth(genotype_field: str, index: int) -> str:
    parts = genotype_field.split(":")
    return parts[index] if index < len(parts) else "."


def _flush_part(rows: list[dict[str, object]], samples: list[str], part_path: Path) -> None:
    frame = pd.DataFrame(rows)
    # int8 keeps the genotype matrix compact (-1..2 fits); metadata stays object/int.
    for s in samples:
        frame[s] = frame[s].astype("int8")
    frame.to_parquet(part_path, engine="pyarrow", index=False)


def ingest(cfg: PopgenConfig) -> IngestResult:
    """Download + parse the configured panel and region VCF(s) into chunked Parquet.

    Returns an :class:`IngestResult` describing the artifacts written under
    ``processed_dir/genotypes/``.
    """
    ensure_dir(cfg.raw_dir)
    ensure_dir(cfg.processed_dir)
    genotypes_dir = ensure_dir(cfg.genotypes_dir)
    for old in genotypes_dir.glob("part-*.parquet"):
        old.unlink()

    # Panel (sample -> population). Small; always fully downloaded.
    download_file(cfg.data.panel_url, cfg.panel_path)

    samples: list[str] = []
    part_idx = 0
    total = 0
    for region in cfg.data.regions:
        logger.info("parsing region chr%s (cap=%d variants)", region.chrom, cfg.data.max_variants)

        buffer: list[dict[str, object]] = []
        with open_vcf(region, cfg.raw_dir) as handle:
            for rec_samples, metadata, dosages in iter_vcf(handle, region, cfg.data.max_variants):
                if not samples:
                    samples = rec_samples
                row: dict[str, object] = dict(metadata)
                row.update(dict(zip(samples, dosages, strict=True)))
                buffer.append(row)
                if len(buffer) >= cfg.process.chunk_size:
                    _flush_part(buffer, samples, genotypes_dir / f"part-{part_idx:05d}.parquet")
                    part_idx += 1
                    total += len(buffer)
                    buffer = []
        if buffer:
            _flush_part(buffer, samples, genotypes_dir / f"part-{part_idx:05d}.parquet")
            part_idx += 1
            total += len(buffer)

    if total == 0:
        raise RuntimeError("ingest produced 0 variants; check region bounds and source URLs")

    samples_path = cfg.processed_dir / "samples.json"
    samples_path.write_text(json.dumps(samples), encoding="utf-8")
    logger.info(
        "ingest complete: %d variants x %d samples in %d parts", total, len(samples), part_idx
    )

    return IngestResult(
        genotypes_dir=genotypes_dir,
        samples_path=samples_path,
        panel_path=cfg.panel_path,
        n_variants=total,
        n_samples=len(samples),
        n_parts=part_idx,
    )


def load_samples(cfg: PopgenConfig) -> list[str]:
    """Load the sample-ID list captured during ingest."""
    return list(json.loads((cfg.processed_dir / "samples.json").read_text(encoding="utf-8")))
