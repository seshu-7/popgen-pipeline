"""FastAPI app exposing the trained super-population classifier and PCA structure.

Endpoints
---------
* ``GET  /health``            liveness + whether the model artifact is loaded
* ``GET  /metadata``          classes, feature count, held-out metrics, sample count
* ``GET  /samples``           processed sample IDs (optionally limited)
* ``POST /predict``           predict from a ``sample_id`` OR a raw ``features`` vector
* ``GET  /predict/{sample}``  convenience GET form of a by-sample prediction
* ``GET  /``                  a tiny dependency-free PCA scatter dashboard (SVG)

The app loads its artifacts (model + feature matrix + PCA coords) on startup from
the config pointed to by ``POPGEN_CONFIG`` (or an explicitly-passed config).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from popgen.analyze import load_model
from popgen.config import PopgenConfig, load_config
from popgen.process import load_feature_matrix

_SUPERPOP_COLORS = {
    "AFR": "#e6194B",
    "AMR": "#f58231",
    "EAS": "#3cb44b",
    "EUR": "#4363d8",
    "SAS": "#911eb4",
}


@dataclass
class AppState:
    pipeline: Pipeline
    classes: list[str]
    feature_ids: list[str]
    x: pd.DataFrame  # samples x variants (index = sample ID)
    meta: pd.DataFrame  # sample, pop, super_pop
    metrics: dict
    coords: pd.DataFrame  # PCA coordinates per sample


def load_state(cfg: PopgenConfig) -> AppState:
    artifact = load_model(cfg)
    x, meta = load_feature_matrix(cfg)
    coords = pd.read_parquet(cfg.pca_coords_path)
    return AppState(
        pipeline=artifact["pipeline"],
        classes=list(artifact["classes"]),
        feature_ids=list(artifact["feature_ids"]),
        x=x,
        meta=meta,
        metrics=dict(artifact["metrics"]),
        coords=coords,
    )


# --- request/response schemas -------------------------------------------------


class PredictRequest(BaseModel):
    sample_id: str | None = Field(None, description="A sample ID from the processed set.")
    features: list[float] | None = Field(
        None, description="Raw genotype-dosage vector in the model's feature order."
    )


class PredictResponse(BaseModel):
    sample_id: str | None
    predicted_super_pop: str
    probabilities: dict[str, float]
    actual_super_pop: str | None = None


def _predict_vector(
    state: AppState, vec: np.ndarray, sample_id: str | None, actual: str | None
) -> PredictResponse:
    proba = state.pipeline.predict_proba(vec.reshape(1, -1))[0]
    probs = {c: float(p) for c, p in zip(state.classes, proba, strict=True)}
    pred = max(probs, key=probs.get)  # type: ignore[arg-type]
    return PredictResponse(
        sample_id=sample_id,
        predicted_super_pop=pred,
        probabilities=probs,
        actual_super_pop=actual,
    )


def _pca_svg(coords: pd.DataFrame, width: int = 640, height: int = 460) -> str:
    """Render a PC1 vs PC2 scatter coloured by super-population as inline SVG."""
    pc1, pc2 = coords["PC1"].to_numpy(), coords["PC2"].to_numpy()
    pad = 40

    def _scale(v: np.ndarray, lo: int, hi: int) -> np.ndarray:
        vmin, vmax = float(v.min()), float(v.max())
        rng = (vmax - vmin) or 1.0
        return lo + (v - vmin) / rng * (hi - lo)

    xs = _scale(pc1, pad, width - pad)
    ys = _scale(pc2, height - pad, pad)  # flip y for screen coords
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" '
        f'fill="{_SUPERPOP_COLORS.get(sp, "#888")}" fill-opacity="0.75"/>'
        for x, y, sp in zip(xs, ys, coords["super_pop"], strict=True)
    )
    legend = "".join(
        f'<circle cx="{width - 90}" cy="{60 + i * 22}" r="5" fill="{c}"/>'
        f'<text x="{width - 78}" y="{64 + i * 22}" font-size="13" fill="#333">{sp}</text>'
        for i, (sp, c) in enumerate(_SUPERPOP_COLORS.items())
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="#fafafa" stroke="#ddd"/>'
        f'<text x="{width / 2:.0f}" y="24" font-size="16" text-anchor="middle" '
        f'font-family="sans-serif" fill="#222">1000 Genomes — PCA of population structure</text>'
        f"{dots}{legend}"
        f'<text x="{width / 2:.0f}" y="{height - 12}" font-size="12" text-anchor="middle" '
        f'fill="#666">PC1 &#8594;</text>'
        f"</svg>"
    )


def create_app(cfg: PopgenConfig | None = None) -> FastAPI:
    """Create the FastAPI app. ``cfg`` overrides the ``POPGEN_CONFIG`` env lookup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = cfg or load_config(os.environ.get("POPGEN_CONFIG", "config/config.yaml"))
        app.state.model = load_state(resolved)
        yield

    app = FastAPI(title="popgen — super-population classifier", version="0.1.0", lifespan=lifespan)

    def state() -> AppState:
        st: AppState = app.state.model
        return st

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_loaded": hasattr(app.state, "model")}

    @app.get("/metadata")
    def metadata() -> dict[str, object]:
        st = state()
        return {
            "classes": st.classes,
            "n_features": len(st.feature_ids),
            "n_samples": int(st.x.shape[0]),
            "accuracy": st.metrics.get("accuracy"),
            "macro_f1": st.metrics.get("macro_f1"),
            "n_components": st.metrics.get("n_components"),
        }

    @app.get("/samples")
    def samples(limit: int = 50) -> dict[str, object]:
        st = state()
        ids = st.x.index.tolist()
        return {"n_samples": len(ids), "samples": ids[: max(0, limit)]}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        st = state()
        if req.sample_id is not None:
            if req.sample_id not in st.x.index:
                raise HTTPException(404, f"unknown sample_id: {req.sample_id}")
            vec = st.x.loc[req.sample_id].to_numpy(dtype="float32")
            actual = st.meta.set_index("sample").loc[req.sample_id, "super_pop"]
            return _predict_vector(st, vec, req.sample_id, str(actual))
        if req.features is not None:
            if len(req.features) != len(st.feature_ids):
                raise HTTPException(
                    422,
                    f"expected {len(st.feature_ids)} features, got {len(req.features)}",
                )
            return _predict_vector(st, np.asarray(req.features, dtype="float32"), None, None)
        raise HTTPException(422, "provide either 'sample_id' or 'features'")

    @app.get("/predict/{sample_id}", response_model=PredictResponse)
    def predict_get(sample_id: str) -> PredictResponse:
        return predict(PredictRequest(sample_id=sample_id))

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        st = state()
        acc = st.metrics.get("accuracy")
        svg = _pca_svg(st.coords)
        return (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>popgen dashboard</title>"
            "<style>body{font-family:sans-serif;margin:2rem;color:#222}"
            "code{background:#f0f0f0;padding:2px 6px;border-radius:4px}</style></head><body>"
            "<h1>popgen — 1000 Genomes population structure</h1>"
            f"<p>Held-out accuracy: <b>{acc:.3f}</b> over {len(st.classes)} super-populations "
            f"({len(st.feature_ids)} SNP features).</p>"
            f"{svg}"
            "<h3>Try a prediction</h3>"
            "<p><code>GET /predict/&lt;sample_id&gt;</code> or "
            '<code>POST /predict {"sample_id": "..."}</code> — '
            "see <code>/samples</code> and <code>/docs</code>.</p>"
            "</body></html>"
        )

    return app


# Module-level app for `uvicorn serve.api:app` (reads POPGEN_CONFIG).
app = create_app()
