# Evaluation results

Produced by the scripts in the parent folder. Question sets: `rag_questions.json` (36 answerable design questions and 10 off-topic or manipulative ones), `rag_questions_holdout.json` (16 answerable questions written after the retrieval design was fixed), `rag_questions_everyday.json` (12 answerable questions in everyday wording, written after the held-out results were known), `rag_questions_slang.json` (12 answerable questions in drivers' slang, written before the second search was added to the pipeline) and `rag_questions_nearmiss.json` (12 questions about the MOT that the documents do not answer).

| File | Produced by | Content |
|---|---|---|
| `retriever_comparison.csv` | `compare_retrievers.py` | Three chunk levels, three embedding models, BM25, dense and hybrid search on the design questions |
| `retrieval_final.csv`, `retrieval_scores.json` | `evaluate_retrieval.py` | The served retrieval on both question sets, with and without the glossary, with 95% intervals; how similarity scores of answerable and off-topic questions compare with the threshold |
| `answer_quality_models_top5.csv` | `evaluate_rag.py` | Three language models compared with 5 retrieved passages |
| `answer_quality_top8.csv`, `answer_quality_top8_verified.csv` | `evaluate_rag.py` | The chosen model with 8 passages, without and with the verification pass (the served configuration) |
| `answer_quality_holdout_top8_verified.csv`, `answer_quality_everyday_top8_verified.csv`, `answer_quality_slang_top8_verified.csv`, `answer_quality_nearmiss_top8_verified.csv` | `evaluate_rag.py --questions ...` | The served configuration on the held-out, the everyday-wording and the near-miss questions |
| `answers_*.csv` | `evaluate_rag.py` | Every answer of each run, with the judge's verdict where one was asked for |
| `agent_scenarios.csv`, `agent_summary.json` | `evaluate_agent.py --runs 3 --judge-runs 1` | The final pass of the 22 agent scenarios against the containers; the first run of each scenario was also sent to the judge |
| `agent_summary_first_pass.json` | earlier build | Summary of an earlier pass, kept for the record |

Reading the results:

- The judge is a larger model from the same provider as the generator. Its verdicts were not compared with labels from a person.
- On 36 questions a proportion of 0.81 has a 95% interval of 0.65 to 0.90, and the differences between settings reported here (glossary, verification pass) are within what chance could produce (exact McNemar p = 0.25 for each).
- `agent_summary_first_pass.json` comes from a build before the agent's answers were verified and before the scenario graders checked refusals, the last-MOT details and file downloads. In that pass the judge was also asked about risk figures, which cited passages cannot support, so its `judged_fully_supported` value is not meaningful.
- `agent_summary.json` and `agent_scenarios.csv` are the three-run evaluation (66 runs). `agent_summary_final_build.json` and `agent_scenarios_final_build.csv` are one further run of the 22 scenarios, without the judge, on the build after the last changes (one rounding rule for every figure, name matching, the second search in the question pipeline): 22 of 22 passed.
