# FrugalRouter-v1 Model Card

## Model type
FrugalRouter-v1 is a cost-aware intent and route classifier for local AI agents. The release contains TF-IDF + LinearSVC classifiers for intent, route, tool, risk level, large-LLM requirement, clarification requirement, and confirmation requirement. It also contains a conservative guarded policy that falls back to `large_llm` when word-level and character-level route classifiers disagree.

## Intended use
Use FrugalRouter-v1 as a front-door router before expensive LLM inference. It is designed for local Python automation tasks such as PDF extraction, OCR, image compression, CSV/Excel cleaning, file conversion, email drafting/rewriting, RAG routing, web-search routing, missing-information detection, and risky-action confirmation.

## Limitations
The dataset is synthetic and template-assisted. Stress-test results reveal false-local errors under unseen phrasing. Production deployments should use thresholds, logs, allow-lists, and conservative fallback.
