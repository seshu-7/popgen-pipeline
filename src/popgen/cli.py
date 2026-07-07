"""Console entry point: ``popgen <command> --config <path>``.

Each pipeline stage is exposed as its own subcommand (so the Snakemake DAG can
call them individually) plus a ``run`` command for the full end-to-end pipeline
and a ``serve`` command that launches the FastAPI app.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from popgen.config import load_config

app = typer.Typer(
    add_completion=False,
    help="Reproducible 1000 Genomes population-structure pipeline.",
    no_args_is_help=True,
)

DEFAULT_CONFIG = Path("config/config.yaml")
ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Path to the YAML config file.")]


def _echo(payload: dict[str, object]) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command()
def ingest(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Download + parse the panel and region VCF(s) into chunked Parquet."""
    from popgen.ingest import ingest as _ingest

    res = _ingest(load_config(config))
    _echo(
        {
            "stage": "ingest",
            "n_variants": res.n_variants,
            "n_samples": res.n_samples,
            "n_parts": res.n_parts,
        }
    )


@app.command()
def validate(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Run data-quality validation on the ingested artifacts."""
    from popgen.validate import validate as _validate

    rep = _validate(load_config(config))
    _echo(
        {
            "stage": "validate",
            "n_variants": rep.n_variants,
            "n_samples": rep.n_samples,
            "n_panel_samples": rep.n_panel_samples,
        }
    )


@app.command()
def process(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Out-of-core (Dask) feature engineering into the sample x variant matrix."""
    from popgen.process import process as _process

    res = _process(load_config(config))
    _echo(
        {
            "stage": "process",
            "n_variants_total": res.n_variants_total,
            "n_variants_kept": res.n_variants_kept,
            "n_samples": res.n_samples,
        }
    )


@app.command()
def analyze(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Train + evaluate the PCA + super-population classifier."""
    from popgen.analyze import analyze as _analyze

    res = _analyze(load_config(config))
    _echo(
        {
            "stage": "analyze",
            "accuracy": res.accuracy,
            "macro_f1": res.macro_f1,
            "n_components": res.n_components,
        }
    )


@app.command()
def run(config: ConfigOpt = DEFAULT_CONFIG, no_validate: bool = False) -> None:
    """Run the full pipeline end-to-end (ingest -> validate -> process -> analyze)."""
    from popgen.pipeline import run_pipeline

    summary = run_pipeline(load_config(config), do_validate=not no_validate)
    _echo({"stage": "run", **summary})


@app.command()
def serve(config: ConfigOpt = DEFAULT_CONFIG) -> None:
    """Launch the FastAPI serving app on the configured host/port."""
    import sys

    import uvicorn

    cfg = load_config(config)
    # The `serve/` package lives at the repo root (not inside the installed
    # package); put it on sys.path so `serve.api` imports, then build the app
    # directly against this config.
    sys.path.insert(0, str(cfg.project_root))
    os.environ["POPGEN_CONFIG"] = str(Path(config).resolve())
    from serve.api import create_app

    uvicorn.run(create_app(cfg), host=cfg.serve.host, port=cfg.serve.port, reload=False)


if __name__ == "__main__":  # pragma: no cover
    app()
