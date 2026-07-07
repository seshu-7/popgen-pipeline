"""popgen — reproducible, out-of-core population-genetics pipeline.

Pipeline stages (see ``popgen.pipeline``):

    ingest  -> validate -> process (Dask, out-of-core) -> analyze (PCA + ML) -> serve

Everything is driven by a single config file (``config/config.yaml``) and is
deterministic given the configured random seed.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
