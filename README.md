# MOT Advisor

A web application that helps a UK car owner prepare for the annual MOT test. The owner describes the car and gets:

- the estimated chance that the car fails its first test attempt, and the areas most likely to cause the failure
- what the official MOT inspection manual says a tester checks in those areas, with the sections cited
- a checklist to tick off, a PDF to print, and a calendar reminder for the test date

The estimate comes from a LightGBM model trained on 1.9 million real MOT tests published by the DVSA and checked on 3.2 million tests from a later month. The explanations come from retrieval over the GOV.UK MOT documents. An agent decides which of the two a message needs, combines them and can save the result.

SWE402 Data Mining coursework, Xiamen University Malaysia.

## Parts of the system

| Service | Technology | Port | Role |
|---|---|---|---|
| frontend | Web page in HTML, CSS and JavaScript, served as static files | 8501 | One screen: the car with its estimate, the conversation with the advisor, saved cases |
| backend | FastAPI | 8000 | Model API, question answering, agent, saved cases and their files |
| mongo | MongoDB 7 | internal | Predictions, questions and answers, agent runs, saved cases, chat sessions |

The backend image contains the trained model, the embedding model and a ready Chroma index, so nothing is downloaded when a container starts. The only outside service is the OpenAI API.

## Run the published images

Needs Docker and an OpenAI API key. No source code is required.

1. Save [compose.hub.yaml](compose.hub.yaml) as `compose.yaml` in an empty folder.
2. Next to it, create a file named `.env` with two lines:

```
OPENAI_API_KEY=your-key
MONGO_PASSWORD=a-password-of-your-choice
```

3. Start everything:

```
docker compose up -d
```

4. Open http://localhost:8501. The API documentation is at http://localhost:8000/docs.

Images: `moon7x/mot-advisor-api:1.0` and `moon7x/mot-advisor-web:1.0` on Docker Hub.

## Build from source

```
cd mot-advisor                # the unpacked source code folder
cp .env.example .env          # then put your key and a database password in .env
pip install fastembed
python scripts/fetch_embedding_model.py
docker compose up -d --build
```

`fetch_embedding_model.py` downloads the 65 MB embedding model into `backend/models/`, which is not kept in the repository. The Docker build copies it into the image and builds the index from the documents in `backend/knowledge_base/`.

### Settings

All settings are environment variables. The first two are required.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none | Key for the hosted language model |
| `MONGO_PASSWORD` | none | Password of the database user created on first start (letters, digits, hyphens) |
| `OPENAI_MODEL` | `gpt-5.4-mini-2026-03-17` | Model used for answers and the agent |
| `RAG_TOP_K` | `8` | Passages retrieved for a question |
| `RAG_VERIFY` | `true` | Second pass that removes statements the cited passages do not support |
| `RAG_REWRITE` | `true` | When the passages seem not to answer, restate the question in the manual's terms and search once more |
| `RETENTION_DAYS` | `90` | Days after which stored messages, conversation history and logged predictions are deleted; `0` keeps them |
| `REQUESTS_PER_MINUTE` | `30` | Limit per client on the endpoints that call the language model |
| `DAILY_TOKEN_BUDGET` | `2000000` | Tokens the language model may use per day; `0` switches the limit off |
| `API_PUBLIC_URL` | `http://localhost:8000` | Where the browser reaches the API (frontend container) |
| `FRONTEND_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Page addresses allowed to call the API (backend container) |

The published ports are bound to `127.0.0.1`. There are no user accounts: saved cases are listed for the browser that created them, and whoever has the id of a case can open it.

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | Model loaded, index size, database reachable |
| `GET /model-info` | Algorithm, features, training data, test metrics |
| `POST /predict` | Failure probability, risk band, likely problem areas, main factors, notes on what limits the estimate |
| `GET /vehicle-names` | Makes and models the model knows, for the suggestions in the form |
| `POST /ask` | Answer from the MOT documents with numbered sources, or a refusal |
| `POST /agent` | One turn of the advisor; returns the answer, tools used, sources, actions and checks |
| `POST /agent/stream` | The same request as a stream of JSON lines: one line per step while the agent works, then the result |
| `GET /stats` | Logged requests, blocked inputs, tool calls, response times, tokens used and estimated cost |
| `GET /cases`, `GET /cases/{id}`, `DELETE /cases/{id}` | Saved cases. The page sends a random `X-Client-Id` header; cases are listed for, and can be deleted by, the browser that created them |
| `GET /cases/{id}/checklist.pdf`, `GET /cases/{id}/reminder.ics` | Files of a saved case, built when requested |

Example:

```
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"vehicle\": {\"make\": \"FORD\", \"model\": \"FIESTA\", \"fuel\": \"Petrol\", \"first_use_date\": \"2014-03-01\", \"mileage\": 82000, \"engine_cc\": 1242, \"postcode_area\": \"M\"}}"
```

## Data mining and the model

Notebook: [notebooks/mot_data_mining.ipynb](notebooks/mot_data_mining.ipynb), with all outputs.

Data: DVSA anonymised MOT tests, class 4 vehicles. April 2025 is used for training (3.2 million tests, 2.4 million after cleaning, of which 1.93 million for fitting and 0.48 million for validation) and October 2025 for testing (3.2 million after cleaning). The previous test of each vehicle is taken from the same month one year earlier. The target is whether the first normal test of the month was failed, counting a pass after an on-the-spot repair as a fail.

The notebook covers cleaning, exploration, association rules between failed components, clustering of car models by failure profile, a comparison of four classifiers and two baselines, tuning, calibration and the choice of risk bands.

Results on October 2025, which the model never saw:

| Model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| Failure rate of the age band | 0.643 | 0.375 | 0.194 |
| Logistic regression | 0.694 | 0.461 | 0.185 |
| LightGBM (served) | 0.710 | 0.483 | 0.182 |

- Calibration: in every tenth of cars ordered by predicted risk, the mean prediction is within 2.1 percentage points of the observed failure rate in October (within 0.7 points on April validation data, measured in 15 bins).
- Risk bands: 10% of cars in the low band fail, 25% in the medium band and 49% in the high band.
- Problem areas: eight separate classifiers rank the areas. For cars that failed on at least one of the eight areas in October, a real failure area is among the top three for 81%, against 77% when the same three areas are given to every car.

An AUC of 0.71 is moderate. The open data has no service history and no measure of condition, so the model separates groups of cars well and cannot be sure about one car. The application shows a probability and a band and never a verdict.

To rerun the notebook, download the monthly files first (about 3 GB):

```
python scripts/fetch_mot_data.py --year 2025 --results 04 10 --items 04 10
python scripts/fetch_mot_data.py --year 2024 --results 04 10 --items 04 10 --skip-lookups
```

## Question answering

- Documents: the MOT inspection manual for cars (introduction, sections 0 to 8 and 10, appendix A), the "Getting an MOT" guide and "Car parts checked at an MOT". 21 pages fetched from the GOV.UK content API with `scripts/fetch_knowledge_base.py`.
- Chunking: one chunk per numbered subsection of the manual, split further at 350 words, with the heading path kept in the text and tables flattened to lines. 280 chunks.
- Embeddings: `BAAI/bge-small-en-v1.5`, run locally with ONNX. Vector store: Chroma. Framework: Haystack.
- Query expansion: a glossary of 15 everyday words mapped to the manual's terms, for example handbrake to parking brake.
- Second attempt: when the passages seem not to answer, the question is restated once in the manual's terms ("the back box is hanging off" becomes a query about an insecure exhaust silencer), searched again and answered from the new passages. A question that is not about a vehicle is not searched twice.
- Generation: the model must cite passages as `[n]` and reply with a fixed marker when the passages do not contain the answer. An answer without a valid citation is rejected. A second pass rewrites the answer so that it keeps only what the cited passages support.

Evaluation, in `backend/evaluation/` (intervals are 95% Wilson intervals):

| Check | Result |
|---|---|
| Retrieval, 36 design questions: expected section first / in the top three | 0.81 (0.65 to 0.90) / 1.00 |
| Retrieval, 16 held-out questions written after the design was fixed | 0.81 (0.57 to 0.93) / 1.00 |
| Answers, 36 design questions | 36 answered, all cite the expected section, all 36 fully supported by their cited passages (judge model) |
| Answers, 16 held-out questions | 14 answered, all 14 fully supported; 2 answerable questions declined |
| Answers, 12 further questions in everyday wording | 12 answered, 11 cite the expected section, all 12 fully supported |
| Answers, 12 questions in drivers' slang, written before the second search was added | 11 answered (8 before it), 10 fully supported |
| Off-topic and manipulative questions declined | 10 of 10 |
| Questions about the MOT that the documents do not answer, declined | 11 of 12 |

What the numbers do not show: the glossary moves three design questions to rank 1 and none of the held-out ones, and the gain from the verification pass (32 to 35 of 36 when the pass was added, 36 of 36 in the final run) is within what chance could produce on 36 questions. The second search (a declined question is restated in the manual's terms and searched again) raised the answered questions outside the design set from 33 to 37 of 40 with none lost, which four gains cannot make statistically significant (exact McNemar p = 0.125). Three questions are still declined: "bald tyres", "spongy brake pedal" and "engine management light".

Other set-ups tried and not kept: MiniLM and bge-base embeddings, BM25, hybrid search with rank fusion, coarser and finer chunks, two other language models. One level coarser chunks score higher at rank 1 (0.86 against 0.72 before the glossary), partly because a large chunk covers several expected sections at once; the subsection level was kept for its better top-three rate and its more precise citations. The comparison tables are in `backend/evaluation/results/`.

## Agent

Built with the Haystack `Agent`. Tools:

| Tool | What it does |
|---|---|
| `predict_mot_risk` | Calls `POST /predict` over HTTP |
| `search_mot_manual` | Retrieves passages, optionally limited to the chapter of one area |
| `save_case` | Stores the car, the prediction and the checklist in MongoDB |
| `create_checklist_pdf` | Marks the saved case as having a PDF, which is built on download |
| `create_mot_reminder` | Adds a calendar reminder for the test date to the case |

Checks that run in code, outside the language model:

- Input: length limit, block of instruction-override attempts, masking of registration plates, emails and phone numbers before anything is stored or sent.
- Scope: a request that is not about the MOT gets a fixed refusal.
- Output: every percentage in the answer must match the model's output or a figure quoted in a retrieved passage, every citation must point to a passage that was retrieved, and the answer must not promise a pass. If a check fails, a fixed answer built from the tool results is returned and the rejected text is logged.
- Verification: one further call rewrites the answer and the saved checklist so that each line keeps only what its cited passage supports. The rewritten answer is used only if it still passes the checks above.
- Tools run one at a time, the number of steps is limited, and what the user says about the last MOT is never dropped silently.
- Cost: every request logs the tokens it used, and the service declines further language model calls once the daily budget is reached.

Evaluation: 22 scenarios, each run three times against the containers (full requests, advice only, follow-ups, missing and invalid details, rule questions, off-topic requests, manipulation, privacy, an unknown car). In the final pass 66 of 66 runs met every requirement (95% interval 0.94 to 1.00). A judge model found the statements about rules fully supported by the cited passages in 10 of 13 answers. Details are in `backend/evaluation/results/`.

## Tests

```
cd backend
python -m pytest tests -q                              # 95 unit tests, no network needed
python -m evaluation.evaluate_retrieval                # retrieval on both question sets, free
python -m evaluation.compare_retrievers                # retrieval set-ups, free
python -m evaluation.evaluate_rag --verify             # answers, needs the API key
python -m evaluation.evaluate_agent --runs 3           # agent, needs the running system and the API key
```

Two workflow files are included for hosting the code on GitHub: one runs the unit tests on every push, the other runs `scripts/check_knowledge_base.py` every week and fails when GOV.UK has changed one of the indexed pages.

## Layout

```
backend/
  app/            FastAPI application: model/, rag/, agent/, actions/, db/
  artifacts/      trained model and model_info.json
  knowledge_base/ downloaded GOV.UK pages
  evaluation/     question sets, evaluation scripts, results
  tests/
frontend/
  site/           the page: index.html, styles.css, app.js
  serve.py        static file server
notebooks/        data mining and modelling notebook
scripts/          data, document and model downloads
compose.yaml      builds the images
compose.hub.yaml  runs the published images
```

## Data sources and licences

- MOT test results and items: DVSA, https://open.data.dvsa.gov.uk/mot-anonymised/index.html, Open Government Licence v3.0.
- MOT inspection manual and guides: GOV.UK, Open Government Licence v3.0.
- Embedding model `BAAI/bge-small-en-v1.5`: MIT licence.

Contains public sector information licensed under the Open Government Licence v3.0.

## Limits

- The estimate describes cars like the one entered. It is not an inspection and not a promise of the result.
- The data is anonymised, so a car cannot be looked up by registration; the owner types in the details. A missing engine size is filled with the median of the same make and model, in training and in the API alike (`scripts/add_engine_medians.py` stores the table with the model).
- The index reflects the pages as downloaded; the date of each page is in `backend/knowledge_base/manifest.json`. `scripts/check_knowledge_base.py` lists the pages GOV.UK has changed since. Updating means running `scripts/fetch_knowledge_base.py` and rebuilding the image.
- The rate limit is kept in memory and counts by client address, which is enough for one backend process on one machine.
