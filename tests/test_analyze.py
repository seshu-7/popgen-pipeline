"""Tests for the PCA + classifier analysis stage."""

from __future__ import annotations

import json

import numpy as np

from popgen.analyze import analyze, load_model
from popgen.config import PopgenConfig
from popgen.process import load_feature_matrix


def test_analyze_produces_artifacts_and_signal(analyzed: PopgenConfig) -> None:
    assert analyzed.model_path.exists()
    assert analyzed.metrics_path.exists()
    assert analyzed.pca_coords_path.exists()

    metrics = json.loads(analyzed.metrics_path.read_text())
    # The fixture has strong, well-separated structure -> the classifier must learn it.
    assert metrics["accuracy"] > 0.7
    assert set(metrics["classes"]) == {"AFR", "AMR", "EAS", "EUR", "SAS"}
    # confusion matrix is square over the classes
    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (5, 5)
    assert cm.sum() == metrics["n_test"]


def test_held_out_split_sizes(analyzed: PopgenConfig) -> None:
    metrics = json.loads(analyzed.metrics_path.read_text())
    total = metrics["n_train"] + metrics["n_test"]
    assert total == 60
    # test_size = 0.25 of 60
    assert metrics["n_test"] == 15


def test_analyze_is_reproducible(processed: PopgenConfig) -> None:
    r1 = analyze(processed)
    r2 = analyze(processed)
    assert r1.to_dict() == r2.to_dict()
    assert r1.confusion_matrix == r2.confusion_matrix


def test_model_artifact_roundtrips(analyzed: PopgenConfig) -> None:
    artifact = load_model(analyzed)
    pipeline = artifact["pipeline"]
    feature_ids = artifact["feature_ids"]

    x, _meta = load_feature_matrix(analyzed)
    assert list(x.columns) == feature_ids  # feature order preserved for serving
    preds = pipeline.predict(x.to_numpy(dtype="float32"))
    assert len(preds) == len(x)
    assert set(preds).issubset(set(artifact["classes"]))

    # probabilities are well-formed
    proba = pipeline.predict_proba(x.to_numpy(dtype="float32"))
    assert proba.shape == (len(x), len(artifact["classes"]))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_pca_coords_written(analyzed: PopgenConfig) -> None:
    import pandas as pd

    coords = pd.read_parquet(analyzed.pca_coords_path)
    assert {"sample", "super_pop", "pop", "PC1", "PC2"}.issubset(coords.columns)
    assert len(coords) == 60
