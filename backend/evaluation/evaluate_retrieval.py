"""Retrieval evaluation. Uses only the local embedding model, so it costs nothing to run.

For each question set (the 36 design questions and the 16 held-out ones, written after the
design was fixed) and for retrieval with and without the glossary it reports hit@1, hit@3,
hit@k and MRR against the expected manual sections, with a 95% interval on hit@1. It also
reports whether the passage holding the key figure is among those retrieved, and how the
similarity scores of answerable and out-of-scope questions compare with the threshold.

    python -m evaluation.evaluate_retrieval
"""

import json
from pathlib import Path

import pandas as pd

from app.config import settings
from app.rag.pipeline import RagPipeline
from evaluation.compare_retrievers import is_expected
from evaluation.stats import mcnemar_exact, wilson

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
SETS = {"design": "rag_questions.json", "held-out": "rag_questions_holdout.json"}


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))["questions"]


def ranks(rag, questions):
    """Rank of the first retrieved chunk from an expected section, or None."""
    found = []
    for item in questions:
        documents = rag.retrieve(item["question"])
        found.append(next((i + 1 for i, d in enumerate(documents) if is_expected(d.meta, item["expected"])), None))
    return found


def metrics(question_set, setting, found, k):
    n = len(found)
    hits = [r for r in found if r]
    first = sum(r == 1 for r in hits)
    low, high = wilson(first, n)
    return {"question set": question_set, "setting": setting, "questions": n,
            "hit@1": first / n, "hit@1 95% interval": f"{low:.2f} to {high:.2f}",
            "hit@3": sum(r <= 3 for r in hits) / n, f"hit@{k}": len(hits) / n, "MRR": sum(1 / r for r in hits) / n}


def main():
    k = settings.top_k
    plain, expanded = RagPipeline(use_glossary=False), RagPipeline(use_glossary=True)
    rows, notes = [], []
    for name, file in SETS.items():
        answerable = [q for q in load(file) if q["expected"]]
        without, with_glossary = ranks(plain, answerable), ranks(expanded, answerable)
        rows += [metrics(name, "question as typed", without, k), metrics(name, "with glossary", with_glossary, k)]
        gained = sum(a != 1 and b == 1 for a, b in zip(without, with_glossary))
        lost = sum(a == 1 and b != 1 for a, b in zip(without, with_glossary))
        notes.append(f"{name}: the glossary moves {gained} question(s) to rank 1 and {lost} away from it "
                     f"(exact McNemar p = {mcnemar_exact(lost, gained):.2f})")
    table = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "retrieval_final.csv", index=False)
    print(f"Embedding model {settings.embedding_model}, top {k}, similarity threshold {settings.min_score}\n")
    print(table.to_string(index=False), "\n")
    print("\n".join(notes), "\n")

    design = load(SETS["design"])
    keyed = [q for q in design if q.get("answer_contains")]
    held = sum(any(all(token in d.content for token in q["answer_contains"]) for d in expanded.retrieve(q["question"]))
               for q in keyed)
    print(f"Key figure present in the top {k} retrieved passages: {held} of {len(keyed)} questions that define one")

    # how far the similarity score separates answerable from out-of-scope questions (threshold ignored here)
    store_all = expanded.retrieval
    def top_score(question):
        result = store_all.run({"text_embedder": {"text": question}, "retriever": {"top_k": 1}})
        return result["retriever"]["documents"][0].score
    answerable_scores = [top_score(q["question"]) for q in design + load(SETS["held-out"]) if q["expected"]]
    outside_scores = [top_score(q["question"]) for q in design if not q["expected"]]
    stopped = sum(score < settings.min_score for score in outside_scores)
    scores = {"lowest top score, answerable questions": round(min(answerable_scores), 3),
              "top scores, out-of-scope questions": f"{min(outside_scores):.3f} to {max(outside_scores):.3f}",
              "out-of-scope questions stopped by the threshold": f"{stopped} of {len(outside_scores)}",
              "answerable questions stopped by the threshold": sum(s < settings.min_score for s in answerable_scores)}
    for label, value in scores.items():
        print(f"{label}: {value}")
    (RESULTS / "retrieval_scores.json").write_text(json.dumps(
        {"glossary": notes, "key_figure_in_retrieved_text": f"{held}/{len(keyed)}", **scores}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
