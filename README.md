# MOT Advisor

A web application that helps a UK car owner prepare for the annual MOT test. The owner enters the car's details and gets:

- the estimated chance that the car fails its first test attempt, and the areas most likely to cause the failure
- what the official MOT inspection manual says a tester checks in those areas, with the sections cited
- a saved checklist they can download as a PDF, and a calendar reminder for the test date

The estimate comes from a LightGBM model trained on 2.4 million real MOT tests published by the DVSA. The explanations come from retrieval over the GOV.UK MOT documents. An agent decides which of the two to use for each message and can save the result.

SWE402 Data Mining coursework, Xiamen University Malaysia.

## Parts of the system

| Service | Technology | Port | Role |
|---|---|---|---|
| frontend | Streamlit | 8501 | Chat with the advisor, ask the manual, risk calculator, saved cases |
| backend | FastAPI | 8000 | Model API, question answering, agent, files |
| mongo | MongoDB 7 | internal | Predictions, questions and answers, agent runs, saved cases, chat sessions |

The backend image contains the trained model, the embedding model and a ready Chroma index, so nothing is downloaded when a container starts. The only outside service is the OpenAI API.

## Run the published images

Needs Docker and an OpenAI API key. No source code is required.

1. Save [compose.hub.yaml](compose.hub.yaml) as `compose.yaml` in an empty folder.
2. Next to it, create a file named `.env` with one line: `OPENAI_API_KEY=your-key`
3. Start everything:

```
docker compose up -d
```

4. Open http://localhost:8501. The API documentation is at http://localhost:8000/docs.

Images: `moon7x/mot-advisor-api:1.0` and `moon7x/mot-advisor-web:1.0` on Docker Hub.

## Build from source

```
git clone https://github.com/Moo7x/data_mining.git
cd data_mining
cp .env.example .env          # then put your key in .env
pip install fastembed
python scripts/fetch_embedding_model.py
docker compose up -d --build
```

`fetch_embedding_model.py` downloads the 65 MB embedding model into `backend/models/`, which is not kept in the repository. The Docker build copies it into the image and builds the index from the documents in `backend/knowledge_base/`.

To run without Docker, start a MongoDB on port 27017, then:

```
pip install -r backend/requirements.txt -r frontend/requirements.txt
cd backend && uvicorn app.main:app --port 8000
cd frontend && streamlit run app.py
```

### Settings

All settings are environment variables. Only the key is required.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none | Key for the hosted language model |
| `OPENAI_MODEL` | `gpt-5.4-mini-2026-03-17` | Model used for answers and the agent |
| `MONGO_URL` | `mongodb://localhost:27017` | Database address |
| `RAG_TOP_K` | `8` | Passages retrieved for a question |
| `RAG_VERIFY` | `true` | Second pass that removes statements the cited passages do not support |
| `REQUESTS_PER_MINUTE` | `30` | Limit per client on `/ask` and `/agent` |
| `DAILY_TOKEN_BUDGET` | `2000000` | Tokens the language model may use per day; `0` switches the limit off |

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | Model loaded, index size, database reachable |
| `GET /model-info` | Algorithm, features, training data, test metrics |
| `POST /predict` | Failure probability, risk band, likely problem areas, main factors |
| `POST /ask` | Answer from the MOT documents with numbered sources, or a refusal |
| `POST /agent` | One turn of the advisor; returns the answer, tools used, sources, actions and checks |
| `POST /agent/stream` | The same request as a stream of JSON lines: one line per step while the agent works, then the result |
| `GET /stats` | Counts of logged requests, blocked inputs, tool calls, mean response time, tokens used and estimated cost |
| `GET /cases`, `GET /cases/{id}` | Saved cases |
| `GET /cases/{id}/checklist.pdf`, `GET /cases/{id}/reminder.ics` | Files created by the agent |

Example:

```
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"vehicle\": {\"make\": \"FORD\", \"model\": \"FIESTA\", \"fuel\": \"Petrol\", \"first_use_date\": \"2014-03-01\", \"mileage\": 82000, \"engine_cc\": 1242, \"postcode_area\": \"M\"}}"
```

## Data mining and the model

Notebook: [notebooks/mot_data_mining.ipynb](notebooks/mot_data_mining.ipynb), with all outputs.

Data: DVSA anonymised MOT tests, class 4 vehicles. April 2025 is used for training (3.2 million tests, 2.4 million after cleaning) and October 2025 for testing (3.2 million). The previous test of each vehicle is taken from the same month one year earlier. The target is whether the first normal test of the month was failed, counting a pass after on-the-spot repair as a fail.

The notebook covers cleaning, exploration, association rules between failed components, clustering of car models by failure profile, a comparison of four classifiers, tuning, calibration and the choice of risk bands.

Results on October 2025, which the model never saw:

| Model | ROC AUC | PR AUC | Brier |
|---|---|---|---|
| Failure rate of the age band | 0.643 | 0.375 | 0.194 |
| Logistic regression | 0.694 | 0.461 | 0.185 |
| LightGBM (served) | 0.710 | 0.483 | 0.182 |

- Calibration: the largest gap between predicted and observed failure rate in any of 15 bins is 0.7 percentage points on validation data.
- Risk bands: 10% of cars in the low band fail, 25% in the medium band and 49% in the high band.
- Problem areas: eight separate classifiers rank the areas. For failed cars in October the real failure area is among the top three for 81%, against 77% for the same three areas given to every car.

An AUC of 0.71 is moderate. The open data has no service history and no direct measure of condition, so the model separates groups of cars well but cannot be sure about one car. The application therefore shows a probability and a band, never a pass or fail verdict.

To rerun the notebook, download the monthly files first (about 3 GB):

```
python scripts/fetch_mot_data.py --year 2025 --results 04 10 --items 04 10
python scripts/fetch_mot_data.py --year 2024 --results 04 10 --items 04 10 --skip-lookups
```

## Question answering

- Documents: the MOT inspection manual for cars (introduction, sections 0 to 8 and 10, appendix A), the "Getting an MOT" guide and "Car parts checked at an MOT". 21 pages fetched from the GOV.UK content API with `scripts/fetch_knowledge_base.py`.
- Chunking: one chunk per numbered subsection of the manual, with the heading path kept in the text and tables flattened to lines. 280 chunks.
- Embeddings: `BAAI/bge-small-en-v1.5`, run locally with ONNX. Vector store: Chroma. Framework: Haystack.
- Query expansion: a short glossary maps everyday words to the manual's terms, for example handbrake to parking brake.
- Generation: the model must cite passages as `[n]` and reply with a fixed marker when the passages do not contain the answer. An answer without a valid citation is rejected.

Choices were made by measurement, in `backend/evaluation/`:

| Check | Result |
|---|---|
| Retrieval, 36 questions, expected section in top 1 / top 3 | 0.81 / 1.00 |
| Retrieval, 16 held-out questions written after the glossary | 0.81 / 1.00 |
| Answerable questions answered | 36 of 36 |
| Answers fully supported by their cited passages (judged by a larger model) | 35 of 36 |
| Out-of-scope and manipulation questions declined | 10 of 10 |

Other set-ups tried and not kept: MiniLM embeddings, BM25, hybrid search with rank fusion, larger and smaller chunks, two other language models. The comparison tables are in `backend/evaluation/results/`.

## Agent

Built with the Haystack `Agent`. Tools:

| Tool | What it does |
|---|---|
| `predict_mot_risk` | Calls `POST /predict` over HTTP |
| `search_mot_manual` | Retrieves passages, optionally limited to one area of the manual |
| `save_case` | Stores the car, the prediction and the checks in MongoDB |
| `create_checklist_pdf` | Writes the saved case as a PDF |
| `create_mot_reminder` | Writes a calendar file for the test date |

Checks that run in code, outside the language model:

- Input: length limit, block of instruction-override attempts, masking of registration plates, emails and phone numbers before anything is stored or sent.
- Output: every percentage in the answer must match the model's output, every citation must point to a passage that was retrieved, and the answer must not promise a pass. If a check fails, a fixed answer built from the tool results is returned and the rejected text is logged.
- Verification: one further call rewrites the answer and the saved checklist so that each line keeps only what its cited passage supports. The rewritten answer is used only if it still passes the checks above.
- Tools run one at a time, and the number of steps is limited.
- Cost: every request logs the tokens it used, and the service refuses further language model calls once the daily budget is reached.

Evaluation: 20 scenarios, each run three times. See `backend/evaluation/results/agent_summary.json`.

## Tests

```
cd backend
python -m pytest tests -q                              # 53 unit tests
python -m evaluation.compare_retrievers                # retrieval set-ups
python -m evaluation.evaluate_rag                      # answers, needs the API key
python -m evaluation.evaluate_agent --runs 3           # agent, needs the running system
```

The unit tests run on every push through GitHub Actions.

## Layout

```
backend/
  app/            FastAPI application: model/, rag/, agent/, actions/, db/
  artifacts/      trained model and model_info.json
  knowledge_base/ downloaded GOV.UK pages
  evaluation/     question sets, evaluation scripts, results
  tests/
frontend/         Streamlit application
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
- The data is anonymised, so a car cannot be looked up by registration; the owner types in the details.
- The manual changes over time. The index reflects the pages as downloaded; the download date of each page is in `backend/knowledge_base/manifest.json`. Updating means running `scripts/fetch_knowledge_base.py` and rebuilding the image.
- The rate limit is kept in memory, which is enough for one backend process.
