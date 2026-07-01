# FrugalRouter-v1

**A cost-, energy-, and water-aware intent router for reducing unnecessary LLM inference in local AI agents.**

FrugalRouter-v1 is a lightweight routing model designed to sit before a large language model and decide whether a user request should be handled by a local Python tool, a local tool pipeline, a small model, a clarification step, a confirmation step, or a large LLM.

The core idea is simple:

> Do not send every small task to a large LLM. Route simple, repetitive, local, and tool-based requests locally first, and reserve expensive LLM inference for genuinely complex tasks.

---

## Paper

**FrugalRouter-v1: A Cost-, Energy-, and Water-Aware Intent Router for Reducing Unnecessary LLM Inference in Local AI Agents**

**Author:** Tarun Singh
**Affiliation:** Independent Researcher, India
**Email:** [krtarunsingh@gmail.com](mailto:krtarunsingh@gmail.com)

**arXiv:** Coming soon
**Code and dataset:** https://github.com/krtarunsingh/frugalrouter

---

## Motivation

Large language models are increasingly used as the default inference layer in AI agents. However, many user requests do not require a large LLM.

Examples:

```text
compress this image below 200kb
extract text from this pdf
rename all files by date
clean duplicate rows from this csv
convert this json into a readable format
send this to him
delete all files from this folder
```

Some of these tasks can be handled by local tools. Some need a small model. Some are ambiguous and should ask a clarification question. Some are risky and require confirmation. Only a subset truly needs a large LLM.

FrugalRouter-v1 studies whether a lightweight intent router can reduce unnecessary LLM calls while preserving routing safety.

---

## What FrugalRouter-v1 Does

Given a user command, FrugalRouter-v1 predicts:

* intent
* route
* tool
* whether a large LLM is needed
* whether clarification is needed
* whether user confirmation is required
* risk level

Example input:

```text
compress this image below 200kb
```

Example output:

```json
{
  "intent": "image_compression",
  "route": "local_tool",
  "tool": "compress_image",
  "needs_large_llm": false,
  "needs_clarification": false,
  "requires_confirmation": false,
  "risk_level": "low"
}
```

---

## Routing Labels

FrugalRouter-v1 uses the following route labels:

| Route               | Meaning                                              |
| ------------------- | ---------------------------------------------------- |
| `local_tool`        | A direct local Python tool can handle the request    |
| `local_pipeline`    | A sequence of local tools can handle the request     |
| `small_model`       | A lightweight local model is enough                  |
| `large_llm`         | A large LLM is needed                                |
| `ask_clarification` | The request is missing required information          |
| `confirm_user`      | The request is risky and needs explicit confirmation |

---

## Benchmark: FrugalAgentBench

This repository includes **FrugalAgentBench**, a benchmark dataset for cost-aware routing in local AI agents.

### Dataset Summary

| Split                       |   Rows |
| --------------------------- | -----: |
| Train                       | 14,000 |
| Validation                  |  3,000 |
| Standard Test               |  3,000 |
| Full Dataset                | 20,000 |
| Unseen-template Stress Test |  3,000 |

The dataset includes English, Hinglish, noisy, ambiguous, and risky commands.

### Dataset Fields

Each row includes:

| Column                  | Description                                           |
| ----------------------- | ----------------------------------------------------- |
| `id`                    | Unique example ID                                     |
| `text`                  | User command                                          |
| `intent`                | Intent label                                          |
| `route`                 | Routing decision                                      |
| `tool`                  | Tool or pipeline selected                             |
| `needs_large_llm`       | Whether large LLM inference is required               |
| `needs_clarification`   | Whether the system should ask for missing information |
| `requires_confirmation` | Whether user confirmation is required                 |
| `risk_level`            | Low, medium, or high risk                             |
| `language_style`        | English, Hinglish, noisy, or mixed                    |
| `complexity`            | Simple, medium, complex, ambiguous, or risky          |
| `template_family`       | Template/paraphrase family ID                         |
| `split`                 | Train, validation, test, or stress                    |

---

## Intent Categories

FrugalAgentBench covers common local-agent workflows, including:

* image compression
* image resizing
* OCR image extraction
* PDF text extraction
* PDF summarization
* document rewriting
* invoice extraction
* payslip extraction
* CSV cleaning
* CSV analysis
* Excel cleaning
* JSON formatting
* file renaming
* file conversion
* email drafting
* email rewriting
* code generation
* code debugging
* database query
* web-search routing
* RAG query routing
* complex reasoning
* missing-information detection
* dangerous-action detection

---

## Main Results

### Standard Test Set

| Prediction Target     | Test Accuracy | Test Macro F1 |
| --------------------- | ------------: | ------------: |
| intent                |        99.73% |        99.73% |
| route                 |        99.90% |        99.75% |
| tool                  |        99.67% |        99.65% |
| risk_level            |       100.00% |       100.00% |
| needs_large_llm       |       100.00% |       100.00% |
| needs_clarification   |        99.90% |        99.35% |
| requires_confirmation |       100.00% |       100.00% |

### Unseen-template Stress Test

| Model                       | Stress Route Accuracy | LLM Avoidance | False-local Rate |
| --------------------------- | --------------------: | ------------: | ---------------: |
| Keyword rules               |                59.83% |        96.00% |           75.00% |
| Naive Bayes + TF-IDF        |                89.70% |        86.47% |           20.00% |
| Word TF-IDF + LinearSVC     |                90.03% |        86.50% |           20.21% |
| Char TF-IDF + LinearSVC     |                91.47% |        86.50% |           23.96% |
| **FrugalRouter-v1 Guarded** |            **90.77%** |    **81.63%** |       **11.25%** |

The guarded release configuration is selected because it reduces unsafe false-local routing on the harder stress test.

---

## Key Metrics

### LLM Avoidance Rate

The percentage of requests not routed to a large LLM.

```text
LLM Avoidance Rate = non_large_llm_routes / total_requests
```

### False-local Rate

The percentage of requests that should have gone to a large LLM but were incorrectly routed locally.

```text
False-local Rate = incorrectly_local_large_llm_tasks / total_large_llm_tasks
```

False-local routing is treated as a safety-critical error because it may cause a system to handle a complex task with an insufficient local method.

---

## Cost, Energy, Carbon, and Water Motivation

FrugalRouter-v1 is motivated by the observation that unnecessary LLM calls create unnecessary:

* API cost
* latency
* energy usage
* carbon emissions
* water demand from data-center cooling and electricity generation

The system is not intended to replace large LLMs. Instead, it acts as a front-door router that decides when a large LLM is actually needed.

A typical deployment pattern is:

```text
User Request
    ↓
FrugalRouter-v1
    ↓
Route Decision
    ├── local_tool
    ├── local_pipeline
    ├── small_model
    ├── ask_clarification
    ├── confirm_user
    └── large_llm
```

---

## Repository Structure

Recommended repository layout:

```text
frugalrouter/
│
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
│
├── paper/
│   ├── frugalrouter_v1_research_paper.pdf
│   ├── frugalrouter_v1_research_paper.docx
│   └── arxiv_source/
│
├── data/
│   ├── frugalagentbench_20000_full.csv
│   ├── frugalagentbench_train.csv
│   ├── frugalagentbench_validation.csv
│   ├── frugalagentbench_test.csv
│   └── frugalagentbench_stress_test.csv
│
├── src/
│   ├── train_evaluate_frugalrouter.py
│   ├── predict_frugalrouter.py
│   └── train_transformer_router.py
│
├── models/
│   ├── word_tfidf_linearsvc/
│   ├── char_tfidf_linearsvc/
│   └── guarded_frugalrouter_v1/
│
├── results/
│   ├── metrics_summary.csv
│   ├── route_safety_metrics.csv
│   ├── latency_metrics.csv
│   └── carbon_footprint_report.csv
│
├── figures/
│   ├── standard_test_accuracy.png
│   ├── stress_test_accuracy.png
│   ├── route_safety_comparison.png
│   └── cost_energy_water_scenario.png
│
└── docs/
    ├── MODEL_CARD.md
    ├── DATASET_CARD.md
    └── REPRODUCIBILITY.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/krtarunsingh/frugalrouter.git
cd frugalrouter
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Train the Baseline Model

```bash
python src/train_evaluate_frugalrouter.py \
  --train data/frugalagentbench_train.csv \
  --validation data/frugalagentbench_validation.csv \
  --test data/frugalagentbench_test.csv \
  --outdir models/frugalrouter_v1
```

On Windows PowerShell:

```powershell
python src/train_evaluate_frugalrouter.py `
  --train data/frugalagentbench_train.csv `
  --validation data/frugalagentbench_validation.csv `
  --test data/frugalagentbench_test.csv `
  --outdir models/frugalrouter_v1
```

---

## Run Prediction

```bash
python src/predict_frugalrouter.py
```

Example:

```text
Command: is pdf ka text nikal ke summary bana do
```

Expected output:

```json
{
  "text": "is pdf ka text nikal ke summary bana do",
  "intent": "pdf_summarization",
  "route": "local_pipeline",
  "tool": "extract_pdf_text+summarize_text",
  "risk_level": "low",
  "needs_large_llm": false,
  "needs_clarification": false,
  "requires_confirmation": false
}
```

---

## Run Stress Test

```bash
python src/train_evaluate_frugalrouter.py \
  --train data/frugalagentbench_train.csv \
  --validation data/frugalagentbench_validation.csv \
  --test data/frugalagentbench_stress_test.csv \
  --outdir models/frugalrouter_v1_stress
```

---

## Optional Transformer Experiment

The repository includes a transformer training script for future comparison with compact models such as MiniLM or DistilBERT.

```bash
python src/train_transformer_router.py \
  --train data/frugalagentbench_train.csv \
  --validation data/frugalagentbench_validation.csv \
  --test data/frugalagentbench_test.csv \
  --label route
```

Transformer results are not included in the main reported results unless they are actually trained and evaluated.

---

## Local Hardware Used

Experiments were conducted on the following local system:

| Component        | Specification                      |
| ---------------- | ---------------------------------- |
| Laptop           | Lenovo LOQ 15                      |
| CPU              | AMD Ryzen 7 7435HS                 |
| RAM              | 24 GB                              |
| GPU              | NVIDIA GeForce RTX 4060 Laptop GPU |
| Operating System | Windows 11                         |
| Location         | Gorakhpur, India                   |

The current baseline models are lightweight classical ML models and can run on CPU-only systems.

---

## Carbon Footprint Reporting

The repository includes an approximate carbon-footprint report for the training and evaluation run.

Reported fields include:

* elapsed time
* assumed CPU power
* estimated energy consumption
* estimated grid carbon factor
* estimated CO₂e emissions
* peak memory usage

These are software-based estimates and should not be interpreted as hardware-metered measurements.

For stronger reporting, future runs may use tools such as CodeCarbon or direct power measurement.

---

## Model Card

### Model Name

FrugalRouter-v1 Guarded

### Model Type

Lightweight intent and route classification system.

### Intended Use

FrugalRouter-v1 is intended for local AI-agent routing. It can be used to decide whether a request should be handled by:

* a local tool
* a local tool pipeline
* a small local model
* a clarification step
* a confirmation step
* a large LLM

### Out-of-Scope Use

FrugalRouter-v1 should not be used as:

* a general-purpose chatbot
* a replacement for a large reasoning model
* an autonomous executor of risky actions
* a safety filter for high-stakes domains without further validation

### Limitations

* The benchmark is synthetic and template-derived.
* Real-world user traffic may be noisier.
* Stress-test false-local errors remain non-zero.
* The model should be used as a routing layer, not as a final decision-maker for sensitive tasks.
* Additional human review is recommended before using the model in production.

---

## Dataset Card

### Dataset Name

FrugalAgentBench

### Dataset Type

Synthetic benchmark dataset for local AI-agent intent routing.

### Languages

* English
* Hinglish
* Noisy/mixed command styles

### Task Type

Multi-class classification and routing prediction.

### Labels

* intent
* route
* tool
* needs_large_llm
* needs_clarification
* requires_confirmation
* risk_level

### Intended Use

The dataset is intended for research on:

* cost-aware AI-agent routing
* LLM call reduction
* local-first AI agents
* small-model routing
* intent classification
* tool-routing benchmarks
* Hinglish command understanding

### Limitations

* Synthetic generation may not cover all real-world language variation.
* The dataset should be supplemented with real anonymized logs before production deployment.
* No private user data is included.

---

## Reproducibility

To reproduce the main baseline:

```bash
pip install -r requirements.txt

python src/train_evaluate_frugalrouter.py \
  --train data/frugalagentbench_train.csv \
  --validation data/frugalagentbench_validation.csv \
  --test data/frugalagentbench_test.csv \
  --outdir models/frugalrouter_v1
```

To reproduce the stress-test results:

```bash
python src/train_evaluate_frugalrouter.py \
  --train data/frugalagentbench_train.csv \
  --validation data/frugalagentbench_validation.csv \
  --test data/frugalagentbench_stress_test.csv \
  --outdir models/frugalrouter_v1_stress
```

The main output files are:

```text
metrics_summary.csv
route_safety_metrics.csv
latency_metrics.csv
carbon_footprint_report.csv
```

---

## Citation

If you use this work, please cite:

```bibtex
@misc{singh2026frugalrouter,
  title        = {FrugalRouter-v1: A Cost-, Energy-, and Water-Aware Intent Router for Reducing Unnecessary LLM Inference in Local AI Agents},
  author       = {Singh, Tarun},
  year         = {2026},
  eprint       = {arXiv:coming-soon},
  archivePrefix = {arXiv},
  primaryClass = {cs.SE},
  url          = {https://github.com/krtarunsingh/frugalrouter}
}
```

After the arXiv paper is published, replace `arXiv:coming-soon` with the final arXiv ID.

---

## License

Recommended licensing:

| Artifact | License     |
| -------- | ----------- |
| Code     | MIT License |
| Dataset  | CC BY 4.0   |
| Paper    | CC BY 4.0   |
| Figures  | CC BY 4.0   |

---

## Roadmap

Planned next steps:

* Train and evaluate MiniLM / DistilBERT baselines
* Add LoRA fine-tuning for small generative routers
* Add real anonymized user-command logs
* Expand beyond English and Hinglish
* Improve false-local routing on adversarial stress tests
* Add direct CodeCarbon-based emissions tracking
* Add water-footprint scenario reporting
* Integrate FrugalRouter-v1 into a working local Python agent demo

---

## Contact

- Tarun Singh
- Independent Researcher, India
- Email: [krtarunsingh@gmail.com](mailto:krtarunsingh@gmail.com)
- GitHub: https://github.com/krtarunsingh
