import json
import os
import sys
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics.pairwise import cosine_similarity

from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
from mlops.monitoring import metrics
from src.local_assistant import MODEL_ID, answer_policy, get_model_runtime

MODEL_VERSION = "1.0"
SUPPORT_THRESHOLD = 0.30
REFUSAL = "I don't have information about that. Please contact support."
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
RAG_PROMPT = (ROOT / "prompts" / "rag_answer.txt").read_text(encoding="utf-8")
_log_lock = Lock()

eta_model: Any | None = None
cancel_model: Any | None = None
threshold = 0.5
support_index: dict[str, Any] | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global eta_model, cancel_model, threshold, support_index

    eta_path = ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = ROOT / "models" / "cancel_pipeline.joblib"
    threshold_path = ROOT / "models" / "cancel_threshold.json"
    missing = [
        path for path in (eta_path, cancel_path, threshold_path) if not path.is_file()
    ]
    if missing:
        missing_paths = ", ".join(str(path.relative_to(ROOT)) for path in missing)
        raise FileNotFoundError(f"Required model artifacts are missing: {missing_paths}")

    eta_model = joblib.load(eta_path)
    cancel_model = joblib.load(cancel_path)
    threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Cancellation threshold must be a finite value between 0 and 1")

    for name, model in (("ETA", eta_model), ("cancellation", cancel_model)):
        feature_step = model.named_steps.get("features")
        feature_function = getattr(feature_step, "func", None)
        if getattr(feature_function, "__name__", None) != "build_features":
            raise RuntimeError(f"{name} pipeline must begin with the saved build_features step")

    index_path = ROOT / "chroma_store" / "tfidf_index.joblib"
    support_index = joblib.load(index_path) if index_path.is_file() else None
    # The support LLM is initialized only when a support request arrives. Hosted
    # deployments can route inference to an API without loading local weights at boot.
    yield


app = FastAPI(title="Order Intelligence API", version=MODEL_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: int | None = None
    customer_id: int
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int = Field(ge=0, le=1)


class SupportInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _order_frame(order: OrderInput) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump(exclude_none=True)])


def _append_prediction_log(
    endpoint: str,
    prediction: Any,
    confidence: float | None,
    latency_ms: float,
    error_type: str | None = None,
) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }
    if error_type is not None:
        event["error_type"] = error_type

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(event, allow_nan=False) + "\n")


def _run_logged_prediction(
    endpoint: str,
    infer: Callable[[], tuple[Any, float | None, bool]],
    *,
    cancel_prediction: bool = False,
) -> tuple[Any, float | None, bool]:
    started = time.perf_counter()
    try:
        prediction, confidence, flagged = infer()
    except Exception as error:
        latency_ms = (time.perf_counter() - started) * 1000
        _append_prediction_log(
            endpoint, None, None, latency_ms, error_type=type(error).__name__
        )
        metrics.record(
            latency_ms,
            error=True,
            cancel_prediction=cancel_prediction,
        )
        raise

    latency_ms = (time.perf_counter() - started) * 1000
    _append_prediction_log(endpoint, prediction, confidence, latency_ms)
    metrics.record(
        latency_ms,
        flagged=flagged,
        cancel_prediction=cancel_prediction,
    )
    return prediction, confidence, flagged


def _model_info(model: Any) -> dict[str, Any]:
    estimator = model.named_steps["model"]
    features = model.named_steps["prep"].get_feature_names_out().tolist()
    return {
        "name": type(estimator).__name__,
        "version": MODEL_VERSION,
        "features": features,
    }


def _require_model(model: Any | None, name: str) -> Any:
    if model is None:
        raise HTTPException(status_code=503, detail=f"{name} model is unavailable")
    return model


@app.get("/")
def welcome() -> dict[str, str]:
    return {"message": "Welcome to the Order Intelligence API", "support_ui": "/ui"}


@app.get("/ui", include_in_schema=False)
def support_ui() -> FileResponse:
    return FileResponse(ROOT / "app" / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    if eta_model is None or cancel_model is None:
        raise HTTPException(status_code=503, detail="Prediction models are unavailable")
    return {
        "models": {
            "eta": _model_info(eta_model),
            "cancel-risk": _model_info(cancel_model),
        },
        "support_retriever": {
            "name": "TF-IDF",
            "version": "local",
            "available": support_index is not None,
        },
        "support_answer_model": {
            "name": get_model_runtime()["model"],
            "provider": get_model_runtime()["provider"],
            "runtime": get_model_runtime()["runtime"],
            "local_model": MODEL_ID,
        },
    }


@app.post("/predict/eta")
def predict_eta(order: OrderInput) -> dict[str, Any]:
    model = _require_model(eta_model, "ETA")

    def infer() -> tuple[float, None, bool]:
        value = float(model.predict(_order_frame(order))[0])
        return value, None, False

    eta_minutes, _, _ = _run_logged_prediction("/predict/eta", infer)
    return {"eta_minutes": eta_minutes, "model_version": MODEL_VERSION}


@app.post("/predict/cancel", include_in_schema=False)
@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderInput) -> dict[str, Any]:
    model = _require_model(cancel_model, "Cancellation")

    def infer() -> tuple[dict[str, Any], float, bool]:
        probability = float(model.predict_proba(_order_frame(order))[0, 1])
        flagged = probability >= threshold
        return {"cancel_probability": probability, "flag": flagged}, probability, flagged

    _, probability, flagged = _run_logged_prediction(
        "/predict/cancel-risk", infer, cancel_prediction=True
    )
    return {
        "cancel_probability": probability,
        "flag": flagged,
        "cancel_flag": flagged,
        "threshold": threshold,
        "model_version": MODEL_VERSION,
    }


def _support_result(
    text: str,
    *,
    refused: bool,
    input_decision: dict[str, bool],
    relevance: float | None = None,
    evaluated: bool = False,
    source: dict[str, Any] | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    answer = sanitize(text)
    return {
        "answer": answer,
        "refused": refused,
        "sources": [source] if source else [],
        "guardrails": {
            "input": input_decision,
            "retrieval_threshold": {
                "minimum": SUPPORT_THRESHOLD,
                "evaluated": evaluated,
                "relevance": relevance,
                "refused": reason == "below_threshold",
            },
            "output_sanitized": answer != text,
            "reason": reason,
        },
    }


@app.post("/support/ask")
def support_ask(request: SupportInput) -> dict[str, Any]:
    input_decision = check_input(request.question)
    if input_decision["blocked"]:
        return _support_result(
            REFUSAL,
            refused=True,
            input_decision=input_decision,
            reason="input_blocked",
        )

    if support_index is None:
        return _support_result(
            REFUSAL,
            refused=True,
            input_decision=input_decision,
            reason="index_unavailable",
        )

    query = support_index["vectorizer"].transform([request.question])
    scores = cosine_similarity(query, support_index["matrix"])[0]
    if scores.size == 0:
        return _support_result(
            REFUSAL,
            refused=True,
            input_decision=input_decision,
            reason="empty_index",
        )

    best = int(np.argmax(scores))
    relevance = float(scores[best])
    if not np.isfinite(relevance) or relevance < SUPPORT_THRESHOLD:
        return _support_result(
            REFUSAL,
            refused=True,
            input_decision=input_decision,
            relevance=relevance,
            evaluated=True,
            reason="below_threshold",
        )

    document = support_index["docs"][best]
    source = {"doc_id": document["doc_id"], "relevance": relevance}
    return _support_result(
        answer_policy(
            request.question,
            f"{document['doc_id']}: {document['text']}",
            RAG_PROMPT,
        ),
        refused=False,
        input_decision=input_decision,
        relevance=relevance,
        evaluated=True,
        source=source,
    )
