FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# the service runs as an unprivileged user and writes nothing to disk after the build
RUN useradd --create-home --uid 1000 app && mkdir /app && chown app:app /app

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HUB_OFFLINE=1 \
    CHROMA_DIR=/app/chroma_db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER app
COPY --chown=app:app models/fastembed /app/.cache/fastembed
COPY --chown=app:app artifacts ./artifacts
COPY --chown=app:app knowledge_base ./knowledge_base
COPY --chown=app:app app ./app

# The embedding model is copied in (see scripts/fetch_embedding_model.py) and the
# knowledge base is embedded at build time, so the image starts with a ready
# index and retrieval needs no network access.
RUN python -m app.rag.store

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
