import json
from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
word_route = joblib.load(MODEL_DIR / "frugalrouter_route_tfidf_linearsvc.joblib")
char_route = joblib.load(MODEL_DIR / "frugalrouter_route_char_tfidf_linearsvc.joblib")
intent = joblib.load(MODEL_DIR / "frugalrouter_intent_tfidf_linearsvc.joblib")
tool = joblib.load(MODEL_DIR / "frugalrouter_tool_tfidf_linearsvc.joblib")
risk = joblib.load(MODEL_DIR / "frugalrouter_risk_level_tfidf_linearsvc.joblib")

def predict(text: str):
    w = word_route.predict([text])[0]
    c = char_route.predict([text])[0]
    fw = joblib.load(MODEL_DIR / "frugalrouter_needs_large_llm_tfidf_linearsvc.joblib").predict([text])[0]
    fc = joblib.load(MODEL_DIR / "frugalrouter_needs_large_llm_char_tfidf_linearsvc.joblib").predict([text])[0]
    if w == "large_llm" or c == "large_llm" or w != c or str(fw).lower() == "true" or str(fc).lower() == "true":
        route = "large_llm"
        guard = True
    else:
        route = c
        guard = False
    return {
        "text": text,
        "intent": intent.predict([text])[0],
        "route": route,
        "tool": tool.predict([text])[0],
        "risk_level": risk.predict([text])[0],
        "guarded_fallback_used": guard,
        "word_route": w,
        "char_route": c,
        "needs_large_llm": route == "large_llm",
        "needs_clarification": route == "ask_clarification",
        "requires_confirmation": route == "confirm_user"
    }

if __name__ == "__main__":
    while True:
        text = input("Command: ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            break
        print(json.dumps(predict(text), indent=2))
