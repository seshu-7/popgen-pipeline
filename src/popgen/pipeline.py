"""Wire the stages together.

``run_pipeline`` runs ingest -> validate -> process -> analyze in order, seeding once
up front. Each stage reads and writes paths off the same config object, so they also
run independently (which is how the Snakemake DAG calls them).
"""

from __future__ import annotations

from typing import Any

from popgen.analyze import analyze
from popgen.config import PopgenConfig
from popgen.ingest import ingest
from popgen.process import process
from popgen.utils import get_logger, set_global_seed
from popgen.validate import validate

logger = get_logger(__name__)


def run_pipeline(cfg: PopgenConfig, *, do_validate: bool = True) -> dict[str, Any]:
    """Run all stages end-to-end and return a summary dict."""
    set_global_seed(cfg.seed)
    logger.info("=== popgen pipeline start (seed=%d) ===", cfg.seed)

    ing = ingest(cfg)
    if do_validate:
        validate(cfg)
    proc = process(cfg)
    res = analyze(cfg)

    summary: dict[str, Any] = {
        "seed": cfg.seed,
        "n_samples": ing.n_samples,
        "n_variants_ingested": ing.n_variants,
        "n_variants_kept": proc.n_variants_kept,
        "accuracy": res.accuracy,
        "macro_f1": res.macro_f1,
        "n_components": res.n_components,
        "model_path": str(cfg.model_path),
        "metrics_path": str(cfg.metrics_path),
    }
    logger.info("=== pipeline complete: acc=%.3f, model=%s ===", res.accuracy, cfg.model_path.name)
    return summary
