"""Generate the small test fixture (committed output lives next to this file).

It's synthetic, so there are no 1000 Genomes licensing issues, but it uses
population-specific allele frequencies so the PCA/classifier tests have real structure
to find instead of noise.

    python data/fixtures/generate_fixture.py

Outputs:
    data/fixtures/toy.vcf.gz     # 5 super-pops x 12 samples, ~500 variants + edge rows
    data/fixtures/toy.panel      # sample -> pop / super_pop / gender
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20130502
SUPER_POPS = ["AFR", "AMR", "EAS", "EUR", "SAS"]
SUB_POP = {"AFR": "YRI", "AMR": "MXL", "EAS": "CHB", "EUR": "GBR", "SAS": "PJL"}
SAMPLES_PER_POP = 12
N_INFORMATIVE = 320   # SNPs with strong between-population AF differences
N_NEUTRAL = 160       # SNPs with weak structure
START_POS = 16050075


def _genotype_token(dosage: int, phased: bool, rng: np.random.Generator) -> str:
    sep = "|" if phased else "/"
    if dosage == 0:
        return f"0{sep}0"
    if dosage == 2:
        return f"1{sep}1"
    # dosage == 1: randomise which haplotype carries the alt allele
    return f"1{sep}0" if rng.random() < 0.5 else f"0{sep}1"


def main() -> None:
    rng = np.random.default_rng(SEED)

    samples: list[str] = []
    sample_pop: list[str] = []
    for sp in SUPER_POPS:
        for i in range(SAMPLES_PER_POP):
            samples.append(f"TOY{sp}{i:02d}")
            sample_pop.append(sp)
    n_samples = len(samples)
    pop_index = {sp: i for i, sp in enumerate(SUPER_POPS)}
    sample_pop_idx = np.array([pop_index[p] for p in sample_pop])

    # Per-population allele frequencies per variant.
    freqs: list[np.ndarray] = []
    for _ in range(N_INFORMATIVE):
        # One population is "high", the rest "low" -> ancestry-informative.
        base = rng.uniform(0.05, 0.25, size=len(SUPER_POPS))
        hi = rng.integers(0, len(SUPER_POPS))
        base[hi] = rng.uniform(0.6, 0.9)
        freqs.append(base)
    for _ in range(N_NEUTRAL):
        base = np.clip(rng.normal(0.5, 0.12, size=len(SUPER_POPS)), 0.05, 0.95)
        freqs.append(base)
    rng.shuffle(freqs)

    # --- write panel ---------------------------------------------------------
    panel_lines = ["sample\tpop\tsuper_pop\tgender"]
    for s, sp in zip(samples, sample_pop, strict=True):
        gender = "male" if rng.random() < 0.5 else "female"
        panel_lines.append(f"{s}\t{SUB_POP[sp]}\t{sp}\t{gender}")
    (HERE / "toy.panel").write_text("\n".join(panel_lines) + "\n", encoding="utf-8")

    # --- write VCF -----------------------------------------------------------
    header = [
        "##fileformat=VCFv4.1",
        "##source=popgen-pipeline synthetic fixture (generate_fixture.py)",
        '##FILTER=<ID=PASS,Description="All filters passed">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "##contig=<ID=22>",
        "#" + "\t".join(
            ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", *samples]
        ),
    ]

    lines: list[str] = list(header)
    pos = START_POS
    bases = ["A", "C", "G", "T"]

    def emit(ref: str, alt: str, tokens: list[str], vid: str, extra_fmt: bool = False) -> None:
        nonlocal pos
        fmt = "GT:DP" if extra_fmt else "GT"
        cells = [f"{t}:30" if extra_fmt else t for t in tokens]
        lines.append(
            "\t".join(
                ["22", str(pos), vid, ref, alt, "100", "PASS", "AC=1", fmt, *cells]
            )
        )
        pos += rng.integers(50, 400)

    for v, fr in enumerate(freqs):
        ref, alt = rng.choice(bases, size=2, replace=False)
        af = fr[sample_pop_idx]
        dosages = rng.binomial(2, af)
        # ~1% missing genotypes
        missing_mask = rng.random(n_samples) < 0.01
        phased = v % 7 != 0  # mostly phased, some unphased to exercise the parser
        tokens = []
        for d, miss in zip(dosages, missing_mask, strict=True):
            if miss:
                tokens.append(".|." if phased else "./.")
            else:
                tokens.append(_genotype_token(int(d), phased, rng))
        # every 25th SNP carries an extra FORMAT field (GT:DP) to test GT extraction
        emit(str(ref), str(alt), tokens, f"rs{900000 + v}", extra_fmt=(v % 25 == 0))

    # --- deliberate edge rows (parser / filter stress) -----------------------
    # multiallelic site
    emit("A", "C,T", [("0|1" if i % 3 else "0|0") for i in range(n_samples)], "rs_multi")
    # indel
    emit("AT", "A", [("0|0" if i % 2 else "0|1") for i in range(n_samples)], "rs_indel")
    # monomorphic SNP (all ref) -> dropped by MAF filter
    emit("G", "A", ["0|0"] * n_samples, "rs_mono")
    # high-missingness SNP -> dropped by missingness filter
    emit("C", "T", ["./." if i % 2 else "0|1" for i in range(n_samples)], "rs_highmiss")

    raw = ("\n".join(lines) + "\n").encode("utf-8")
    with gzip.open(HERE / "toy.vcf.gz", "wb") as fh:
        fh.write(raw)

    print(f"wrote {HERE / 'toy.vcf.gz'} ({len(freqs) + 4} variants, {n_samples} samples)")
    print(f"wrote {HERE / 'toy.panel'}")


if __name__ == "__main__":
    main()
