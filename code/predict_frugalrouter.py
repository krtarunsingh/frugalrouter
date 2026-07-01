from __future__ import annotations

import json
from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).resolve().parent
LABELS = [
    "intent",
    "route",
    "tool",
    "risk_level",
    "needs_large_llm",
    "needs_clarification",
    "requires_confirmation",
]
MODEL_SUFFIX = "tfidf_linearsvc"
models = {
    label: joblib.load(MODEL_DIR / f"frugalrouter_{label}_{MODEL_SUFFIX}.joblib")
    for label in LABELS
}


def _to_bool(value):
    return str(value).lower() == "true"


def predict(text: str) -> dict:
    output = {"text": text}
    for label, model in models.items():
        pred = model.predict([text])[0]
        if label in {"needs_large_llm", "needs_clarification", "requires_confirmation"}:
            output[label] = _to_bool(pred)
        else:
            output[label] = str(pred)
    return output


if __name__ == "__main__":
    print("FrugalRouter baseline inference. Type 'exit' to stop.")
    while True:
        text = input("
Command: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        print(json.dumps(predict(text), indent=2, ensure_ascii=False))
