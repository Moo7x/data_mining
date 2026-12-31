"""Compare chunking levels, embedding models and retrieval methods.

For every answerable test question the script checks whether a chunk from one
of the expected sections is returned, and at which rank. It reports hit rate at
1, 3 and 5 and the mean reciprocal rank, so the configuration used by the
application is chosen from measurements.

    python -m evaluation.compare_retrievers
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastembed import TextEmbedding
from haystack import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore

from app.rag.chunking import chunk_knowledge_base

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE.parent / "knowledge_base" / "raw"
MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
]
SPLIT_LEVELS = [2, 3, 4]
TOP_K = 5
RRF_K = 60


def is_expected(meta, expected):
    number = meta["section_number"]
    for key in expected:
        # a coarser chunk (5.2) contains the expected subsection (5.2.3), and a
        # finer chunk (8.2.1.2) lies inside the expected section (8.2.1)
        if number and (number == key or key.startswith(number + ".") or number.startswith(key + ".")):
            return True
        if meta["section"].startswith(key) or meta["page_title"].startswith(key):
            return True
    return False


def dense_ranking(model, chunks, questions):
    doc_vectors = np.array(list(model.embed([c.text for c in chunks])))
    query_vectors = np.array(list(model.embed(questions)))
    doc_vectors /= np.linalg.norm(doc_vectors, axis=1, keepdims=True)
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)
    scores = query_vectors @ doc_vectors.T
    return np.argsort(-scores, axis=1), scores


def bm25_ranking(chunks, questions, depth=30):
    store = InMemoryDocumentStore()
    store.write_documents([Document(id=str(i), content=c.text) for i, c in enumerate(chunks)])
    rankings = []
    for question in questions:
        found = store.bm25_retrieval(query=question, top_k=depth)
        rankings.append([int(doc.id) for doc in found])
    return rankings


def fuse(rank_a, rank_b, depth=30):
    """Reciprocal rank fusion of two rankings."""
    scores = {}
    for ranking in (rank_a[:depth], rank_b[:depth]):
        for position, index in enumerate(ranking):
            scores[index] = scores.get(index, 0) + 1 / (RRF_K + position + 1)
    return sorted(scores, key=scores.get, reverse=True)


def score(rankings, chunks, expected_lists):
    ranks = []
    for ranking, expected in zip(rankings, expected_lists):
        position = next((i + 1 for i, idx in enumerate(ranking[:TOP_K]) if is_expected(chunks[idx].meta, expected)), None)
        ranks.append(position)
    found = [r for r in ranks if r]
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in found) / n,
        "hit@3": sum(r <= 3 for r in found) / n,
        "hit@5": len(found) / n,
        "MRR": sum(1 / r for r in found) / n,
    }, ranks


def main():
    items = json.loads((BASE / "rag_questions.json").read_text(encoding="utf-8"))["questions"]
    answerable = [q for q in items if q["expected"]]
    questions = [q["question"] for q in answerable]
    expected = [q["expected"] for q in answerable]

    rows, misses = [], {}
    for level in SPLIT_LEVELS:
        chunks = chunk_knowledge_base(RAW_DIR, split_level=level)
        bm25 = bm25_ranking(chunks, questions)
        metrics, _ = score(bm25, chunks, expected)
        rows.append({"split_level": level, "chunks": len(chunks), "embedding": "-", "method": "BM25", **metrics})
        for name in MODELS:
            dense, _ = dense_ranking(TextEmbedding(name), chunks, questions)
            dense = [list(r) for r in dense]
            for method, rankings in (("dense", dense), ("hybrid (RRF)", [fuse(d, b) for d, b in zip(dense, bm25)])):
                metrics, ranks = score(rankings, chunks, expected)
                rows.append({"split_level": level, "chunks": len(chunks), "embedding": name.split("/")[-1], "method": method, **metrics})
                misses[(level, name, method)] = [q["id"] for q, r in zip(answerable, ranks) if r is None]

    table = pd.DataFrame(rows).round(3)
    out_dir = BASE / "results"
    out_dir.mkdir(exist_ok=True)
    table.to_csv(out_dir / "retriever_comparison.csv", index=False)
    print(f"{len(questions)} answerable questions, top_k = {TOP_K}\n")
    print(table.sort_values(["MRR", "hit@5"], ascending=False).to_string(index=False))

    best = table.sort_values(["MRR", "hit@5"], ascending=False).iloc[0]
    print("\nQuestions with no expected section in the top", TOP_K, "for the best configuration:")
    for key, ids in misses.items():
        if key[0] == best["split_level"] and key[1].endswith(best["embedding"]) and key[2] == best["method"]:
            print(" ", ids or "none")


if __name__ == "__main__":
    main()
