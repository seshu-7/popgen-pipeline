"""PCA + super-population classifier.

PCA on the genotype matrix (the usual way to surface population structure) feeds a
multinomial logistic regression that predicts the super-population label. The split is
stratified, PCA uses the full SVD solver, and everything takes the config seed, so two
runs give identical metrics. The fitted ``StandardScaler -> PCA -> LogisticRegression``
pipeline is saved with joblib for serving.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from popgen.config import PopgenConfig
from popgen.process import load_feature_matrix
from popgen.utils import ensure_dir, get_logger, set_global_seed

logger = get_logger(__name__)


@dataclass
class AnalyzeResult:
    accuracy: float
    macro_f1: float
    n_train: int
    n_test: int
    n_features: int
    n_components: int
    classes: list[str]
    confusion_matrix: list[list[int]]
    per_class: dict[str, dict[str, float]]
    explained_variance_ratio: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_features": self.n_features,
            "n_components": self.n_components,
            "classes": self.classes,
            "confusion_matrix": self.confusion_matrix,
            "per_class": self.per_class,
            "explained_variance_ratio": self.explained_variance_ratio,
        }


def build_pipeline(cfg: PopgenConfig, n_components: int) -> Pipeline:
    """Construct the deterministic scale -> PCA -> logistic-regression pipeline."""
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "pca",
                PCA(
                    n_components=n_components,
                    svd_solver="full",  # deterministic; exact for these matrix sizes
                    random_state=cfg.seed,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg.analyze.classifier.C,
                    max_iter=cfg.analyze.classifier.max_iter,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )


def analyze(cfg: PopgenConfig) -> AnalyzeResult:
    """Train + evaluate the classifier on a held-out split and persist artifacts."""
    set_global_seed(cfg.seed)
    ensure_dir(cfg.artifacts_dir)

    x_df, meta = load_feature_matrix(cfg)
    feature_ids = list(x_df.columns)
    x = x_df.to_numpy(dtype="float32")
    y = meta["super_pop"].to_numpy()

    # PCA components cannot exceed the rank available in the training split.
    n_components = min(cfg.analyze.n_components, x.shape[1], x.shape[0] - 1)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=cfg.analyze.test_size, random_state=cfg.seed, stratify=y
    )
    pipeline = build_pipeline(cfg, n_components)
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    classes = sorted(np.unique(y).tolist())
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()
    report = classification_report(
        y_test, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    per_class = {
        c: {
            "precision": float(report[c]["precision"]),
            "recall": float(report[c]["recall"]),
            "f1": float(report[c]["f1-score"]),
            "support": float(report[c]["support"]),
        }
        for c in classes
    }
    evr = pipeline.named_steps["pca"].explained_variance_ratio_.tolist()

    result = AnalyzeResult(
        accuracy=acc,
        macro_f1=macro_f1,
        n_train=int(x_train.shape[0]),
        n_test=int(x_test.shape[0]),
        n_features=int(x.shape[1]),
        n_components=int(n_components),
        classes=classes,
        confusion_matrix=cm,
        per_class=per_class,
        explained_variance_ratio=evr,
    )

    # Persist model artifact (pipeline + metadata needed to serve predictions).
    artifact = {
        "pipeline": pipeline,
        "classes": classes,
        "feature_ids": feature_ids,
        "n_components": n_components,
        "seed": cfg.seed,
        "metrics": result.to_dict(),
    }
    joblib.dump(artifact, cfg.model_path)
    cfg.metrics_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    # PCA coordinates for every sample -> powers the serving/dashboard visualization.
    coords = pipeline[:-1].transform(x)  # scaler + PCA only
    n_plot = min(10, coords.shape[1])
    coords_df = pd.DataFrame(coords[:, :n_plot], columns=[f"PC{i + 1}" for i in range(n_plot)])
    coords_df.insert(0, "sample", meta["sample"].to_numpy())
    coords_df["super_pop"] = y
    coords_df["pop"] = meta["pop"].to_numpy()
    coords_df.to_parquet(cfg.pca_coords_path, engine="pyarrow", index=False)

    logger.info(
        "analyze: acc=%.3f macro_f1=%.3f (train=%d test=%d, %d PCs of %d features)",
        acc,
        macro_f1,
        result.n_train,
        result.n_test,
        n_components,
        x.shape[1],
    )
    return result


def load_model(cfg: PopgenConfig) -> dict[str, Any]:
    """Load the persisted model artifact dict."""
    if not cfg.model_path.exists():
        raise FileNotFoundError(f"model artifact not found: {cfg.model_path}; run analyze first")
    return dict(joblib.load(cfg.model_path))
