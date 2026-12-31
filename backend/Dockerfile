FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HUB_OFFLINE=1 \
    CHROMA_DIR=/app/chroma_db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/fastembed /app/.cache/fastembed
COPY artifacts ./artifacts
COPY knowledge_base ./knowledge_base
COPY app ./app

# The embedding model is copied in (see scripts/fetch_embedding_model.py) and the
# knowledge base is embedded at build time, so the image starts with a ready
# index and retrieval needs no network access.
RUN python -m app.rag.store

# run as an unprivileged user; the service writes nothing to disk
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
