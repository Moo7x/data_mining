"""Download the embedding model into backend/models so it can be copied into the image.

The Docker build then needs no access to the model hub, and the container
never downloads anything at start-up. Run this once before `docker compose build`.
"""

import sys
from pathlib import Path

from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
TARGET = Path(__file__).resolve().parents[1] / "backend" / "models" / "fastembed"

if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    try:
        vector = next(iter(TextEmbedding(MODEL, cache_dir=str(TARGET)).embed(["brake pads"])))
    except Exception as error:
        sys.exit(f"Could not download {MODEL}: {error}")
    if not list(TARGET.rglob("*.onnx")):
        sys.exit(f"No model file was written to {TARGET}; the download did not complete.")
    size = sum(p.stat().st_size for p in TARGET.rglob("*") if p.is_file()) / 1e6
    print(f"{MODEL} saved to {TARGET} ({size:.0f} MB, {len(vector)} dimensions)")
