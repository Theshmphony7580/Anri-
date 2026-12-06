FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH=/app/src \
    PORT=8000

WORKDIR /app

# Create non-root user and writable runtime directories (data/, cache/parsed/, qdrant_data/)
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/cache/parsed /app/qdrant_data \
    && chown -R appuser:appuser /app

# Install slim dependencies first for Docker layer caching
COPY requirements-render.txt .
RUN pip install --no-cache-dir -r requirements-render.txt

# Copy application source and dashboard static SPA assets
COPY --chown=appuser:appuser src/ ./src/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health')" || exit 1

CMD ["sh", "-c", "exec uvicorn dashboard.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
