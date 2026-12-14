# Zomato Order Intelligence Platform

A synthetic end-to-end order intelligence project covering data preparation, ETA regression, cancellation-risk scoring, customer analytics, policy retrieval, and model monitoring. This is an educational simulation using generated data; it is not affiliated with or an official product of Zomato.

> This README is kept at `README.md/README.md`. Run the commands below from the repository root.

## What’s included

- **Data foundation:** reproducible synthetic data, cleaning, imputation, outlier checks, exploratory analysis, and statistical comparisons.
- **ETA prediction:** a scikit-learn regression pipeline with reusable feature engineering and a saved model artifact.
- **Cancellation risk:** rare-event classification, out-of-fold threshold selection, and a saved threshold for inference.
- **Customer intelligence:** customer segmentation, order anomaly detection, and an item-based restaurant recommender.
- **Support assistant:** a browser-based chat page backed by a local TF-IDF help-center index and Qwen 2.5 0.5B Instruct for locally generated, policy-grounded answers, with input checks, low-relevance refusals, and output sanitization.
- **Streamlit frontend:** a chat and prediction UI that connects to the FastAPI service.
- **MLOps checks:** data-quality gates, numeric and categorical drift checks, fairness summaries, and prediction logging.
- **FastAPI service:** prediction, support, model-info, and health endpoints. The support page is served at `/ui`.

## Architecture

```text
Synthetic source data
        |
        v
Part A: clean, audit, split, impute
        +-- Part B: ETA and cancellation models --> models/
        +-- Part B: neural challenger
        +-- Part C: customer segments, anomalies, recommendations
        +-- Part D: help-center index -----------> chroma_store/
                                                     |
                                                     v
                                      FastAPI API + browser support UI
                                                ^
                                                | HTTP
                                      Streamlit frontend

                                      Part E: drift and oversight reports
```

## Repository layout

```text
app/                         FastAPI application and support chat UI
streamlit_app.py             Streamlit frontend for the FastAPI service
chroma_store/                Local TF-IDF retrieval index
data/                        Synthetic CSV and JSON data
docs/                        Model cards, decisions, verification log
experiments/                 Experiment tracking output
guardrails/                  Input and output safety checks
logs/                        Local prediction JSONL log
mlops/                       Monitoring, drift, and release gates
models/                      Trained models and cancellation threshold
prompts/                     Prompt examples and evaluation rubric
reports/                     Analysis and model reports
scripts/                     Part A–E runnable entry points
src/                         Shared cleaning and feature code
tests/                       API behavior and parity checks
README.md/README.md          This project guide
requirements.txt                 Streamlit frontend dependencies
requirements/full.txt            Full pinned project dependencies
Dockerfile/Dockerfile        Container recipe (see Container note)
```

## Requirements and setup

- Python 3.11
- A shell with Python virtual-environment support

From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/full.txt
```

The support assistant runs locally and does not require an external API key. The first run downloads `Qwen/Qwen2.5-0.5B-Instruct` and `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face; subsequent runs use the local Hugging Face cache. Both models run on CPU. On Windows PowerShell, activate `.venv` with `.venv\Scripts\Activate.ps1` and set the import path before running scripts:

```powershell
$env:PYTHONPATH = "."
```

## Reproduce the pipeline

Run each command from the repository root, in order. Later stages depend on data, models, or indexes written by earlier stages.

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/PartA_clean_and_audit.py
PYTHONPATH=. python scripts/PartB_eta.py
PYTHONPATH=. python scripts/PartB_cancel.py
PYTHONPATH=. python scripts/PartB_neural.py
PYTHONPATH=. python scripts/PartC_intelligence.py
PYTHONPATH=. python scripts/PartD_build_index.py
PYTHONPATH=. python scripts/PartD_support.py
PYTHONPATH=. python scripts/PartE_checks.py
PYTHONPATH=. python tests/api_checks.py
```

The generator uses seed `2026`; analysis and model scripts use fixed seeds where applicable. It recreates the synthetic data files under `data/`. The pipeline writes models to `models/`, the retrieval index to `chroma_store/`, reports to `reports/`, and experiment results to `experiments/`.

## Data

The generator creates orders, restaurants, customers, a separate user–restaurant ratings panel, support tickets, anomaly labels, and a small policy knowledge base.

The raw order table contains 12,400 rows, including 400 exact duplicates. Part A removes duplicates and invalid values, standardizes types and categories, and creates a 9,568-row training split and 2,392-row test split. Missing values are imputed using training-set statistics. Order features include timestamp, city, item count, basket value, distance, preparation time, rider load, weather, payment mode, ETA, and cancellation outcome.

`refund_issued` is post-outcome information and is excluded from order-time model features to avoid leakage. The dataset and policies are synthetic; their distributions and results should not be treated as representative of real marketplace operations.

## Run the API and support UI

After generating the model artifacts and support index, start the service from the repository root:

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Support chat: <http://127.0.0.1:8000/ui>
- Interactive API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

## Run the Streamlit frontend

The Streamlit app is a frontend for the separately running FastAPI service. Keep the frontend and backend in separate Python environments because their Starlette requirements differ. Create a frontend environment and set `API_BASE_URL` to the backend URL:

```bash
python3.11 -m venv .venv-streamlit
source .venv-streamlit/bin/activate
python -m pip install -r requirements.txt
API_BASE_URL=http://127.0.0.1:8000 streamlit run streamlit_app.py
```

In Streamlit Community Cloud, select `streamlit_app.py` as the app file, then enter the deployed FastAPI URL in the sidebar.

Deploy the FastAPI backend separately. For a Render web service, use `python -m pip install -r requirements/full.txt` as the build command and `python -m uvicorn app.main:app --host 0.0.0.0 --port $PORT` as the start command. The API currently loads the local Qwen model during startup, so a 512 MiB service can run out of memory.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Welcome response |
| `GET` | `/ui` | Support chat UI |
| `GET` | `/health` | Service health status |
| `GET` | `/info` | Prediction models and support model metadata |
| `POST` | `/predict/eta` | Estimate delivery time in minutes |
| `POST` | `/predict/cancel-risk` | Return cancellation probability, flag, and threshold |
| `POST` | `/support/ask` | Retrieve a policy answer or refuse unsafe/out-of-scope requests |

Prediction requests use a validated order payload. `weather` must be `clear`, `rain`, or `heavy_rain`; count and positive-value fields have basic range checks. The support endpoint includes the matching policy ID in `sources` when it answers.

Example request to the support assistant:

```bash
curl -X POST http://127.0.0.1:8000/support/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does ZPOL-GC-04 say?"}'
```

The live API uses TF-IDF to retrieve a policy and passes only that policy text and the question to the local Qwen model. Input checks run before retrieval, responses are sanitized, and low-relevance or out-of-scope questions receive a refusal instead of being sent to the model. The offline Part D evaluation also compares BM25, reciprocal-rank fusion, and hybrid retrieval re-ranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Ticket triage and answer judging use the same local Qwen model; malformed triage and judge outputs are counted as invalid rather than silently replaced.

## Reports and sample results

See `reports/` for the detailed outputs and `docs/` for model cards, decision records, and the verification log. A recorded run on the generated dataset reported:

- **ETA:** test RMSE of about 5.37 minutes, compared with a 14.75-minute training-mean baseline.
- **Cancellation:** test PR-AUC of about 0.357; the operating threshold is selected from training out-of-fold predictions.
- **Customer segmentation:** three segments selected by the Dunn-index comparison.
- **Support retrieval:** the most recent Part D run measured Hit@3 of 0.812 and MRR of 0.790 for hybrid RRF re-ranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`.

These are results for the generated data and recorded run, not production guarantees. Re-run the pipeline after changing code or data.

## Monitoring, privacy, and safety

Prediction events are appended to `logs/predictions.jsonl`. The API log records prediction metadata and latency, not raw request bodies. Review `.gitignore` before sharing generated runtime files.

The assistant model is `Qwen/Qwen2.5-0.5B-Instruct`, loaded with Hugging Face Transformers and run locally on CPU; the retrieval reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`, also local on CPU. The input guard blocks known instruction-override and secret-exfiltration patterns. The output guard redacts common email, phone, and payment-card patterns and removes non-allowlisted links. These deterministic checks are safeguards, not a guarantee of complete detection.

Model artifacts use Python serialization formats such as joblib. Only load artifacts generated by this project or another trusted source; loading an untrusted pickle/joblib file can execute code.

## Tests

Run the API checks from the repository root:

```bash
PYTHONPATH=. python tests/api_checks.py
```

The checks cover health and prediction routes, request validation, parity between API and offline model predictions, and refusal of an injection attempt. The verification log records a prior successful run; re-run tests to validate your current environment.

## Container note

A Dockerfile is present at `Dockerfile/Dockerfile`, but container builds have not been verified.

## Limitations

- The data and policies are synthetic and intended for demonstration only.
- Cancellation risk is a decision-support signal, not a basis for automatically penalizing users or restaurants; retain human oversight.
- Small subgroup counts and distribution shift can make fairness and drift estimates noisy.
- TF-IDF retrieval is a deterministic baseline and may miss semantically related questions.
- The API and model artifacts are a local prototype, not a production-hardened service.
