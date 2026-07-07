# Reproducible container: installs the exact locked environment (uv.lock) and
# runs the pipeline. Default command runs the pipeline on the committed fixture
# (no network required); override CMD to run the full config or serve the API.
#
#   docker build -t popgen-pipeline .
#   docker run --rm popgen-pipeline                       # fixture pipeline
#   docker run --rm -p 8000:8000 popgen-pipeline \
#       popgen serve --config config/fixture.yaml         # serve the API
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

# uv pinned to the version that generated uv.lock, for byte-reproducible installs.
RUN pip install --no-cache-dir uv==0.11.27

WORKDIR /app

# Dependency manifests + source first, so `uv sync` layer caches across code edits
# to config/serve/etc.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Application code + the tiny fixture (large data is downloaded at runtime, never baked in).
COPY config ./config
COPY serve ./serve
COPY workflow ./workflow
COPY data/fixtures ./data/fixtures

EXPOSE 8000

# Fixture run works offline and exercises every stage end-to-end.
CMD ["popgen", "run", "--config", "config/fixture.yaml"]
