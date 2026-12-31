# Evaluation results

Produced by the scripts in the parent folder. Question sets: `rag_questions.json` (36 answerable, 10 out of scope or manipulative) and `rag_questions_holdout.json` (16, written after the retrieval design was fixed).

| File | Content |
|---|---|
| `retriever_comparison.csv` | Three chunk levels, three embedding models, BM25, dense and hybrid search on the 36 answerable questions |
| `retrieval_final.csv` | The chosen set-up with and without the glossary |
| `answer_quality_models_top5.csv` | Three language models compared with 5 retrieved passages |
| `answer_quality_top8.csv` | The chosen model with 8 passages, no verification |
| `answer_quality_top8_verified.csv` | The same with the verification pass (the served configuration) |
| `answers_*.csv` | Every answer of each run, with the judge's verdict |
| `agent_scenarios.csv` | Second pass of the 20 agent scenarios, 3 runs each, against the containers, with the judge's verdict on rule statements |
| `agent_summary.json` | Summary of that pass |
| `agent_summary_first_pass.json` | Summary of the first pass (60 of 60 runs passed) |

Notes on the agent results:

- In the first pass the judge was also asked about risk figures and saved cases, which the cited passages cannot support, so its `judged_fully_supported` value is not meaningful. The prompt was corrected for the second pass to cover statements about MOT rules only.
- The last five runs of the second pass (a19 runs 2 and 3, a20 runs 1 to 3) ended with the language model provider's "no credits remaining" error. They are marked `provider_error` and left out of the pass rate. The service returned its failure message or its fixed answer in each case.
