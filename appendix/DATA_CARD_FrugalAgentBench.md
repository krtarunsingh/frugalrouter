# FrugalAgentBench Data Card

FrugalAgentBench is a 20,000-example synthetic benchmark for cost-aware intent routing in local AI agents. It includes English, Hinglish, and noisy commands across 25 intents and 7 route labels. A separate 3,000-example unseen-template stress set is included for robustness evaluation.

## Fields
`id`, `text`, `intent`, `route`, `tool`, `needs_large_llm`, `needs_clarification`, `requires_confirmation`, `risk_level`, `language_style`, `complexity`, `expected_action`, `template_family`, `split`, `source_type`.

## Splits
Train: 14,000; validation: 3,000; standard test: 3,000; stress test: 3,000.
