# ─────────────────────────────────────────────────────────────────
# RAG Playground
#
# Uses CPU-only torch (~700 MB) instead of the default CUDA build
# (~2 GB) to keep the image small enough for Docker Desktop.
#
# Deps are installed in three separate RUN steps so Docker can
# cache each layer independently – a bus-error mid-extraction
# will only redo the affected layer, not everything.
# ─────────────────────────────────────────────────────────────────
FROM python:3.11.9-slim-bookworm

LABEL org.opencontainers.image.title="RAG Playground" \
      org.opencontainers.image.version="1.0.0"

# Non-root user
RUN useradd -m -u 1000 raguser

WORKDIR /app

RUN pip install --upgrade pip setuptools wheel --no-cache-dir

# ── Layer 1: CPU-only torch (biggest single package, cached alone) ──
COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

# ── Layer 2: transformers + sentence-transformers ──────────────────
COPY requirements-transformers.txt .
RUN pip install --no-cache-dir -r requirements-transformers.txt

# ── Layer 3: all other application deps ───────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ─────────────────────────────────────────────
COPY app/ ./app/

# Pre-download NLTK tokenizer data (as root to avoid permissions issues)
RUN python -c "\
import nltk; \
nltk.download('punkt',     download_dir='/app/nltk_data', quiet=True); \
nltk.download('punkt_tab', download_dir='/app/nltk_data', quiet=True)"

RUN mkdir -p /app/chroma_db /app/nltk_data /app/.hf_cache /app/.st_cache && \
    chown -R raguser:raguser /app

USER raguser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    NLTK_DATA=/app/nltk_data \
    CHROMA_PERSIST_DIRECTORY=/app/chroma_db \
    HF_HOME=/app/.hf_cache \
    SENTENCE_TRANSFORMERS_HOME=/app/.st_cache \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info"]
