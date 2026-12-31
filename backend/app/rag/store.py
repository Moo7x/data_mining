"""Vector store for the knowledge base.

Chunks are embedded locally with a small ONNX model and kept in a persistent
Chroma collection, so the index survives restarts and no API call is needed to
embed a question.
"""

from haystack import Document, Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.fastembed import FastembedDocumentEmbedder
from haystack_integrations.document_stores.chroma import ChromaDocumentStore

from ..config import settings
from .chunking import chunk_knowledge_base


def open_store():
    return ChromaDocumentStore(
        collection_name=settings.collection,
        persist_path=str(settings.chroma_dir),
        distance_function="cosine",
    )


def build_index(store=None):
    """Chunk the saved pages, embed them and write them to Chroma.

    Chunk ids are stable, so running this again overwrites the same entries
    instead of adding duplicates.
    """
    store = store or open_store()
    chunks = chunk_knowledge_base(settings.knowledge_base_dir)
    documents = [Document(id=chunk.meta["chunk_id"], content=chunk.text, meta=chunk.meta) for chunk in chunks]

    indexing = Pipeline()
    indexing.add_component("embedder", FastembedDocumentEmbedder(model=settings.embedding_model, progress_bar=False))
    indexing.add_component("writer", DocumentWriter(document_store=store, policy=DuplicatePolicy.OVERWRITE))
    indexing.connect("embedder.documents", "writer.documents")
    indexing.run({"embedder": {"documents": documents}})
    return store.count_documents()


def ensure_index():
    store = open_store()
    if store.count_documents() == 0:
        build_index(store)
    return store


if __name__ == "__main__":
    print("Chunks in the index:", build_index())
