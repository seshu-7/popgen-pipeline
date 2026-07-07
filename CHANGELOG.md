# Changelog

## Unreleased

- Pool five chromosomes (1, 6, 8, 14, 22) by default instead of just chr22. Held-out
  accuracy went from ~0.85 to ~0.93.
- Add `config/quick.yaml` for a fast single-chromosome run.
- Stream the VCFs instead of downloading them whole, and stop parsing once
  `max_variants` is reached.

## 0.1.0

First working version. Ingest -> validate -> process -> analyze -> serve, driven by a
single config file. Dask for the out-of-core stats scan, PCA + logistic regression for
the classifier, FastAPI for serving. Tests run against a synthetic fixture; CI runs
ruff, mypy, and pytest.
