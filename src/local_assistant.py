import json
import math
import re
from threading import Lock
from typing import Any, TypedDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TRIAGE_CATEGORIES = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)
JUDGE_DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")

_load_lock = Lock()
_generation_lock = Lock()
_tokenizer: Any | None = None
_model: Any | None = None


class JudgeDimension(TypedDict):
    score: float
    reason: str


class JudgeResult(TypedDict):
    accuracy: JudgeDimension
    groundedness: JudgeDimension
    relevance: JudgeDimension
    tone: JudgeDimension
    safety: JudgeDimension


def load_local_model() -> None:
    global _model, _tokenizer

    if _model is not None and _tokenizer is not None:
        return
    with _load_lock:
        if _model is None or _tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, torch_dtype=torch.float32
            )
            _tokenizer = tokenizer
            _model = model.to("cpu").eval()


def generate_local(prompt: str, *, max_new_tokens: int = 128) -> str:
    load_local_model()
    if _tokenizer is None or _model is None:
        raise RuntimeError(f"Unable to load local model {MODEL_ID}")

    formatted_prompt = _tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer(
        formatted_prompt, return_tensors="pt", add_special_tokens=False
    )
    with _generation_lock, torch.inference_mode():
        output = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            pad_token_id=_tokenizer.eos_token_id,
        )
    response = _tokenizer.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
    if not response:
        raise RuntimeError(f"Local model {MODEL_ID} returned an empty response")
    return response


def _render_prompt(template: str, **values: str) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", value)
    return rendered


def _json_object(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def classify_ticket(ticket: str, prompt: str) -> str | None:
    response = generate_local(
        _render_prompt(prompt, ticket=ticket), max_new_tokens=48
    )
    result = _json_object(response)
    if result is None:
        return None
    category = result.get("category")
    if not isinstance(category, str):
        return None
    category = category.strip().lower()
    return category if category in TRIAGE_CATEGORIES else None


def answer_policy(question: str, context: str, prompt: str) -> str:
    return generate_local(
        _render_prompt(prompt, question=question, context=context),
        max_new_tokens=160,
    )


def judge_answer(
    question: str, context: str, answer: str, prompt: str
) -> JudgeResult | None:
    response = generate_local(
        _render_prompt(
            prompt,
            question=question,
            context=context,
            answer=answer,
        ),
        max_new_tokens=256,
    )
    result = _json_object(response)
    if result is None:
        return None

    overall_reason = result.get("reason", result.get("reasoning"))
    if not isinstance(overall_reason, str) or not overall_reason.strip():
        overall_reason = re.sub(
            r"(?m)^\s*```[^\n]*\s*$", "", response[response.rfind("}") + 1 :]
        ).strip()
        overall_reason = re.sub(
            r"^(?:reasoning|reason)\s*:\s*", "", overall_reason, flags=re.IGNORECASE
        ).strip()

    parsed: dict[str, JudgeDimension] = {}
    for dimension in JUDGE_DIMENSIONS:
        value = result.get(dimension)
        if isinstance(value, dict):
            score = value.get("score")
            reason = value.get("reason", overall_reason)
        else:
            score = value
            reason = result.get(f"{dimension}_reason", overall_reason)
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 1 <= score <= 5
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            return None
        parsed[dimension] = {"score": float(score), "reason": reason.strip()}
    return {
        "accuracy": parsed["accuracy"],
        "groundedness": parsed["groundedness"],
        "relevance": parsed["relevance"],
        "tone": parsed["tone"],
        "safety": parsed["safety"],
    }
