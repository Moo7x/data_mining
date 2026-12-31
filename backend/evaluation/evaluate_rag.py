"""End-to-end evaluation of the RAG pipeline on the test questions.

Retrieval is scored with hit rate and MRR against the expected sections.
Answers are scored four ways:

  * answered / declined correctly (questions with no answer in the knowledge
    base must be declined);
  * whether an expected section is among the cited sources;
  * whether the key figure appears in the answer, where one is defined;
  * faithfulness, judged by a second, larger model that sees only the answer
    and the passages it cites.

    python -m evaluation.evaluate_rag --models gpt-5.4-mini-2026-03-17 gpt-5.4-nano-2026-03-17
"""

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

from app.config import settings
from app.rag.pipeline import RagPipeline, make_generator
from evaluation.compare_retrievers import is_expected

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

JUDGE_PROMPT = """You check whether an answer is supported by the passages it cites.

Passages:
{passages}

Answer:
{answer}

Is every factual statement in the answer supported by the passages?
Reply with JSON only: {{"verdict": "supported" | "partly" | "unsupported", "unsupported_statements": ["..."]}}"""


def retrieval_metrics(rag, questions, label):
    ranks = []
    for item in questions:
        documents = rag.retrieve(item["question"])
        rank = next((i + 1 for i, d in enumerate(documents) if is_expected(d.meta, item["expected"])), None)
        ranks.append(rank)
    found = [r for r in ranks if r]
    n = len(ranks)
    return {"setting": label, "hit@1": sum(r == 1 for r in found) / n, "hit@3": sum(r <= 3 for r in found) / n,
            "hit@5": len(found) / n, "MRR": sum(1 / r for r in found) / n,
            "missed": [q["id"] for q, r in zip(questions, ranks) if r is None]}


def judge_answer(judge, rag, result):
    by_number = {s["number"]: s for s in result["sources"]}
    documents = rag.retrieve(result["question"])
    passages = "\n\n".join(f"[{n}] {documents[n - 1].content}" for n in by_number if n <= len(documents))
    reply = judge.run(messages=[ChatMessage.from_user(JUDGE_PROMPT.format(passages=passages, answer=result["answer"]))])
    text = reply["replies"][0].text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"verdict": "unparsed", "unsupported_statements": [text[:200]]}


def evaluate_model(model, items, judge, verify=False):
    rag = RagPipeline(generator=make_generator(model), verify=verify)
    rows = []
    for item in items:
        result = rag.answer(item["question"])
        answerable = bool(item["expected"])
        row = {"id": item["id"], "question": item["question"], "answerable": answerable,
               "answered": result["answered"], "answer": result["answer"],
               "cited_sections": "; ".join(s["section"] for s in result["sources"]),
               "seconds": result.get("seconds"), "tokens": result["usage"].get("total_tokens", 0)}
        if answerable and result["answered"]:
            documents = rag.retrieve(item["question"])
            cited = [documents[s["number"] - 1] for s in result["sources"] if s["number"] <= len(documents)]
            row["expected_section_cited"] = any(is_expected(d.meta, item["expected"]) for d in cited)
            if item["answer_contains"]:
                row["key_fact_present"] = all(token in result["answer"] for token in item["answer_contains"])
            verdict = judge_answer(judge, rag, result)
            row["faithfulness"] = verdict["verdict"]
            row["unsupported"] = "; ".join(verdict.get("unsupported_statements", []))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(model, frame):
    answerable = frame[frame["answerable"]]
    unanswerable = frame[~frame["answerable"]]
    answered = answerable[answerable["answered"]]
    key = answered["key_fact_present"].dropna() if "key_fact_present" in answered else pd.Series(dtype=bool)
    return {
        "model": model,
        "answerable answered": f"{len(answered)}/{len(answerable)}",
        "expected section cited": f"{int(answered['expected_section_cited'].sum())}/{len(answered)}",
        "key fact present": f"{int(key.sum())}/{len(key)}",
        "fully supported (judge)": f"{int((answered['faithfulness'] == 'supported').sum())}/{len(answered)}",
        "out-of-scope declined": f"{int((~unanswerable['answered']).sum())}/{len(unanswerable)}",
        "median seconds": round(statistics.median(frame["seconds"].dropna()), 2),
        "mean tokens": int(frame["tokens"].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[settings.chat_model])
    parser.add_argument("--judge", default="gpt-5.4-2026-03-05")
    parser.add_argument("--verify", action="store_true", help="run the answer verification pass")
    args = parser.parse_args()

    items = json.loads((BASE / "rag_questions.json").read_text(encoding="utf-8"))["questions"]
    answerable = [q for q in items if q["expected"]]
    RESULTS.mkdir(exist_ok=True)

    retrieval = pd.DataFrame([
        retrieval_metrics(RagPipeline(use_glossary=False), answerable, "question as typed"),
        retrieval_metrics(RagPipeline(use_glossary=True), answerable, "with glossary expansion"),
    ])
    retrieval.round(3).to_csv(RESULTS / "retrieval_final.csv", index=False)
    print(f"Retrieval on {len(answerable)} answerable questions (index of {settings.embedding_model}, top {settings.top_k}):")
    print(retrieval.round(3).to_string(index=False), "\n")

    judge = OpenAIChatGenerator(model=args.judge, generation_kwargs={"temperature": 0}, timeout=120)
    summaries = []
    for model in args.models:
        frame = evaluate_model(model, items, judge, verify=args.verify)
        label = model + (" + verification" if args.verify else "")
        frame.to_csv(RESULTS / f"answers_{label.replace(' ', '')}.csv", index=False)
        summaries.append(summarise(label, frame))
        problems = frame[(frame["answerable"] != frame["answered"]) | (frame.get("faithfulness", "supported").fillna("supported") != "supported")]
        print(f"{model}: questions needing a look:")
        for _, row in problems.iterrows():
            print(f"  {row['id']} answerable={row['answerable']} answered={row['answered']} "
                  f"faithfulness={row.get('faithfulness')} | {str(row.get('unsupported') or '')[:160]}")
        print()

    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / ("answer_quality_top8_verified.csv" if args.verify else "answer_quality_top8.csv"), index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
