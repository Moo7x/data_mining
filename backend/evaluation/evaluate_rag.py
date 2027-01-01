"""Evaluation of the answers of the RAG pipeline on a set of test questions.

Retrieval on its own is scored in evaluate_retrieval.py. Answers are scored four ways:

  * answered / declined correctly (questions with no answer in the knowledge
    base must be declined);
  * whether an expected section is among the cited sources;
  * whether the key figure appears in the answer, where one is defined;
  * faithfulness, judged by a second, larger model that sees only the answer
    and the passages it cites.

    python -m evaluation.evaluate_rag --verify
    python -m evaluation.evaluate_rag --verify --questions rag_questions_holdout.json
    python -m evaluation.evaluate_rag --verify --questions rag_questions_nearmiss.json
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


def judge_answer(judge, result):
    by_number = {s["number"]: s for s in result["sources"]}
    documents = result["documents"]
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
        result = rag.answer(item["question"], keep_documents=True)
        answerable = bool(item["expected"])
        row = {"id": item["id"], "question": item["question"], "answerable": answerable,
               "answered": result["answered"], "answer": result["answer"],
               "cited_sections": "; ".join(s["section"] for s in result["sources"]),
               "seconds": result.get("seconds"), "tokens": result["usage"].get("total_tokens", 0),
               "restated_as": result.get("restated_as", "")}
        if answerable and result["answered"]:
            documents = result["documents"]
            cited = [documents[s["number"] - 1] for s in result["sources"] if s["number"] <= len(documents)]
            row["expected_section_cited"] = any(is_expected(d.meta, item["expected"]) for d in cited)
            if item.get("answer_contains"):
                row["key_fact_present"] = all(token in result["answer"] for token in item["answer_contains"])
            verdict = judge_answer(judge, result)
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
        "expected section cited": f"{int(answered['expected_section_cited'].sum()) if len(answered) else 0}/{len(answered)}",
        "key fact present": f"{int(key.sum())}/{len(key)}",
        "fully supported (judge)": f"{int((answered['faithfulness'] == 'supported').sum()) if len(answered) else 0}/{len(answered)}",
        "out-of-scope declined": f"{int((~unanswerable['answered']).sum())}/{len(unanswerable)}",
        "median seconds": round(statistics.median(frame["seconds"].dropna()), 2),
        "mean tokens": int(frame["tokens"].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[settings.chat_model])
    parser.add_argument("--judge", default="gpt-5.4-2026-03-05")
    parser.add_argument("--verify", action="store_true", help="run the answer verification pass")
    parser.add_argument("--questions", default="rag_questions.json",
                        help="question file in this folder: the design set, rag_questions_holdout.json or rag_questions_nearmiss.json")
    parser.add_argument("--ids", nargs="+", help="evaluate only these questions and replace their rows in the stored results")
    args = parser.parse_args()

    items = json.loads((BASE / args.questions).read_text(encoding="utf-8"))["questions"]
    if args.ids:
        items = [item for item in items if item["id"] in args.ids]
    RESULTS.mkdir(exist_ok=True)
    tag = "" if args.questions == "rag_questions.json" else "_" + Path(args.questions).stem.replace("rag_questions_", "")

    judge = OpenAIChatGenerator(model=args.judge, generation_kwargs={"temperature": 0}, timeout=120)
    summaries = []
    for model in args.models:
        frame = evaluate_model(model, items, judge, verify=args.verify)
        label = model + (" + verification" if args.verify else "")
        path = RESULTS / f"answers{tag}_{label.replace(' ', '')}.csv"
        if args.ids:
            stored = pd.read_csv(path)
            order = list(stored["id"])
            frame = pd.concat([stored[~stored["id"].isin(args.ids)], frame]).set_index("id").loc[order].reset_index()
        frame.to_csv(path, index=False)
        summaries.append(summarise(label, frame))
        faithfulness = frame["faithfulness"].fillna("supported") if "faithfulness" in frame else "supported"
        problems = frame[(frame["answerable"] != frame["answered"]) | (faithfulness != "supported")]
        print(f"{model}: questions needing a look:")
        for _, row in problems.iterrows():
            print(f"  {row['id']} answerable={row['answerable']} answered={row['answered']} "
                  f"faithfulness={row.get('faithfulness')} | {str(row.get('unsupported') or '')[:160]}")
        print()

    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / (f"answer_quality{tag}_top8_verified.csv" if args.verify else f"answer_quality{tag}_top8.csv"), index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
