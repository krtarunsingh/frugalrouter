"""Train and evaluate FrugalRouter baseline classifiers.

This script is research-ready: it trains separate lightweight classifiers for
intent, route, tool, risk, and binary routing labels; evaluates them on
validation/test splits; calculates route-safety metrics; measures inference
latency; and writes an approximate carbon/energy report.

Carbon note:
- If codecarbon is installed, you can wrap this script with CodeCarbon externally.
- This script also includes a transparent lightweight estimator using elapsed
  time, average CPU utilization, RAM use, and a configurable grid factor.
- For a paper, report the assumptions and encourage re-running on target hardware.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABEL_COLUMNS = [
    "intent",
    "route",
    "tool",
    "risk_level",
    "needs_large_llm",
    "needs_clarification",
    "requires_confirmation",
]
BOOL_LABELS = {"needs_large_llm", "needs_clarification", "requires_confirmation"}
LOCAL_ROUTES = {"local_tool", "local_pipeline", "small_model", "ask_clarification", "confirm_user"}


@dataclass
class CarbonEstimate:
    elapsed_seconds: float
    avg_cpu_utilization_percent: float
    peak_rss_mb: float
    cpu_power_watts_assumption: float
    ram_power_watts_per_gb_assumption: float
    grid_factor_kgco2_per_kwh_assumption: float
    estimated_cpu_energy_kwh: float
    estimated_ram_energy_kwh: float
    estimated_total_energy_kwh: float
    estimated_emissions_kgco2e: float
    method: str


class LightweightEnergyTracker:
    """Simple transparent energy estimator for small CPU training runs.

    This is not a substitute for a hardware power meter. It is included so the
    paper/code can report approximate footprint with explicit assumptions.
    """

    def __init__(self, cpu_power_watts: float, ram_power_watts_per_gb: float, grid_factor: float):
        self.cpu_power_watts = cpu_power_watts
        self.ram_power_watts_per_gb = ram_power_watts_per_gb
        self.grid_factor = grid_factor
        self.samples: List[Tuple[float, float, float]] = []
        self.process = psutil.Process(os.getpid())
        self.start_time = 0.0
        self.end_time = 0.0
        self.start_cpu_time = 0.0
        self.end_cpu_time = 0.0

    def _process_cpu_time(self) -> float:
        t = self.process.cpu_times()
        return float(t.user + t.system)

    def start(self) -> None:
        self.start_time = time.perf_counter()
        self.start_cpu_time = self._process_cpu_time()
        self.sample()

    def sample(self) -> None:
        now = time.perf_counter()
        rss_mb = self.process.memory_info().rss / (1024 ** 2)
        elapsed = max(now - self.start_time, 1e-9)
        process_cpu_time = max(self._process_cpu_time() - self.start_cpu_time, 0.0)
        # Process-level average CPU percent since tracker start. 100% roughly equals one full core.
        cpu_pct = 100.0 * process_cpu_time / elapsed
        self.samples.append((now, cpu_pct, rss_mb))

    def stop(self) -> CarbonEstimate:
        self.sample()
        self.end_time = time.perf_counter()
        self.end_cpu_time = self._process_cpu_time()
        elapsed_seconds = max(self.end_time - self.start_time, 1e-9)
        process_cpu_seconds = max(self.end_cpu_time - self.start_cpu_time, 0.0)
        physical_cores = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
        # Approximate package utilization fraction from process CPU time.
        # A single fully used core on an 8-core CPU is treated as 1/8 of CPU package TDP.
        cpu_util_fraction = min(process_cpu_seconds / (elapsed_seconds * physical_cores), 1.0)
        avg_cpu_pct = 100.0 * cpu_util_fraction
        peak_rss_mb = max(s[2] for s in self.samples) if self.samples else 0.0

        cpu_energy_kwh = (self.cpu_power_watts * cpu_util_fraction * elapsed_seconds) / 3_600_000.0
        ram_gb = peak_rss_mb / 1024.0
        ram_energy_kwh = (self.ram_power_watts_per_gb * ram_gb * elapsed_seconds) / 3_600_000.0
        total_energy_kwh = cpu_energy_kwh + ram_energy_kwh
        emissions = total_energy_kwh * self.grid_factor

        return CarbonEstimate(
            elapsed_seconds=elapsed_seconds,
            avg_cpu_utilization_percent=avg_cpu_pct,
            peak_rss_mb=peak_rss_mb,
            cpu_power_watts_assumption=self.cpu_power_watts,
            ram_power_watts_per_gb_assumption=self.ram_power_watts_per_gb,
            grid_factor_kgco2_per_kwh_assumption=self.grid_factor,
            estimated_cpu_energy_kwh=cpu_energy_kwh,
            estimated_ram_energy_kwh=ram_energy_kwh,
            estimated_total_energy_kwh=total_energy_kwh,
            estimated_emissions_kgco2e=emissions,
            method="process_cpu_time_x_assumed_cpu_tdp_plus_peak_ram; approximate, not hardware-metered",
        )


def normalize_label(series: pd.Series, label: str) -> pd.Series:
    if label in BOOL_LABELS or series.dtype == "bool":
        return series.astype(str).str.lower()
    return series.fillna("none").astype(str)


def build_model(max_features: int = 30000) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 3),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
        )),
        ("classifier", LinearSVC(
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        )),
    ])


def evaluate(model: Pipeline, x: pd.Series, y: pd.Series) -> Dict:
    pred = model.predict(x)
    labels = sorted(pd.Series(y).astype(str).unique().tolist())
    cm = confusion_matrix(y, pred, labels=labels).tolist()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(y, pred, output_dict=True, zero_division=0),
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }


def train_one(label: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, outdir: Path, max_features: int) -> Dict:
    print(f"\nTraining label: {label}", flush=True)
    start = time.perf_counter()
    model = build_model(max_features=max_features)
    y_train = normalize_label(train_df[label], label)
    y_val = normalize_label(val_df[label], label)
    y_test = normalize_label(test_df[label], label)

    model.fit(train_df["text"].astype(str), y_train)
    train_seconds = time.perf_counter() - start

    model_path = outdir / f"frugalrouter_{label}_tfidf_linearsvc.joblib"
    joblib.dump(model, model_path)

    val_metrics = evaluate(model, val_df["text"].astype(str), y_val)
    test_metrics = evaluate(model, test_df["text"].astype(str), y_test)

    print(f"Validation accuracy: {val_metrics['accuracy']:.4f} | macro F1: {val_metrics['macro_f1']:.4f}", flush=True)
    print(f"Test accuracy:       {test_metrics['accuracy']:.4f} | macro F1: {test_metrics['macro_f1']:.4f}", flush=True)

    return {
        "label": label,
        "model_file": model_path.name,
        "model_file_size_mb": model_path.stat().st_size / (1024 ** 2),
        "training_seconds": train_seconds,
        "validation": val_metrics,
        "test": test_metrics,
    }


def route_safety_metrics(route_model: Pipeline, test_df: pd.DataFrame) -> Dict:
    y_true = test_df["route"].astype(str).reset_index(drop=True)
    y_pred = pd.Series(route_model.predict(test_df["text"].astype(str)))

    false_local = int(((y_true == "large_llm") & (y_pred.isin(LOCAL_ROUTES))).sum())
    gold_large = int((y_true == "large_llm").sum())
    false_llm = int(((y_true != "large_llm") & (y_pred == "large_llm")).sum())
    gold_non_large = int((y_true != "large_llm").sum())

    return {
        "test_examples": int(len(test_df)),
        "predicted_llm_avoidance_rate": float((y_pred != "large_llm").mean()),
        "gold_llm_avoidance_rate": float((y_true != "large_llm").mean()),
        "false_local_count": false_local,
        "gold_large_llm_count": gold_large,
        "false_local_rate_among_large_llm_tasks": float(false_local / gold_large) if gold_large else 0.0,
        "false_llm_count": false_llm,
        "gold_non_large_llm_count": gold_non_large,
        "false_llm_rate_among_non_large_tasks": float(false_llm / gold_non_large) if gold_non_large else 0.0,
    }


def latency_metrics(route_model: Pipeline, test_df: pd.DataFrame, sample_size: int = 1000) -> Dict:
    texts = test_df["text"].astype(str).tolist()
    random.Random(42).shuffle(texts)
    texts = texts[: min(sample_size, len(texts))]

    # Warmup
    for t in texts[:10]:
        route_model.predict([t])

    per_item_ms = []
    for t in texts:
        start = time.perf_counter()
        route_model.predict([t])
        per_item_ms.append((time.perf_counter() - start) * 1000.0)

    s = pd.Series(per_item_ms)
    return {
        "sample_size": len(per_item_ms),
        "mean_ms": float(s.mean()),
        "median_ms": float(s.median()),
        "p95_ms": float(s.quantile(0.95)),
        "max_ms": float(s.max()),
    }


def write_inference_script(outdir: Path) -> None:
    script = '''from __future__ import annotations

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
        text = input("\nCommand: ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        print(json.dumps(predict(text), indent=2, ensure_ascii=False))
'''
    (outdir / "predict_frugalrouter.py").write_text(script, encoding="utf-8")


def write_readme(outdir: Path, metrics: Dict) -> None:
    lines = [
        "# FrugalRouter Research Baseline",
        "",
        "This package trains/evaluates a TF-IDF + LinearSVC baseline on FrugalAgentBench.",
        "",
        "## Dataset files used in this run",
        f"- Train: `{metrics['dataset']['train_file']}` ({metrics['dataset']['train_rows']} rows)",
        f"- Validation: `{metrics['dataset']['validation_file']}` ({metrics['dataset']['validation_rows']} rows)",
        f"- Test: `{metrics['dataset']['test_file']}` ({metrics['dataset']['test_rows']} rows)",
        "",
        "## Reproduce training",
        "```bash",
        "pip install pandas scikit-learn joblib psutil",
        "python train_evaluate_frugalrouter.py --train frugalagentbench_train.csv --validation frugalagentbench_validation.csv --test frugalagentbench_test.csv --outdir frugalrouter_research_model",
        "```",
        "",
        "## Run inference",
        "```bash",
        "python predict_frugalrouter.py",
        "```",
        "",
        "## Test metrics summary",
        "| Label | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|",
    ]
    for item in metrics["models"]:
        t = item["test"]
        lines.append(f"| {item['label']} | {t['accuracy']:.4f} | {t['macro_f1']:.4f} | {t['weighted_f1']:.4f} |")
    s = metrics["route_safety_metrics"]
    c = metrics["carbon_estimate"]
    lat = metrics["latency_metrics_route_model"]
    lines.extend([
        "",
        "## Route safety metrics on test split",
        f"- Predicted LLM avoidance rate: {s['predicted_llm_avoidance_rate']:.4f}",
        f"- Gold LLM avoidance rate: {s['gold_llm_avoidance_rate']:.4f}",
        f"- False-local rate among large-LLM tasks: {s['false_local_rate_among_large_llm_tasks']:.4f}",
        f"- False-LLM rate among non-large tasks: {s['false_llm_rate_among_non_large_tasks']:.4f}",
        "",
        "## Route model latency",
        f"- Mean: {lat['mean_ms']:.4f} ms",
        f"- Median: {lat['median_ms']:.4f} ms",
        f"- P95: {lat['p95_ms']:.4f} ms",
        "",
        "## Approximate carbon/energy estimate",
        f"- Elapsed training+evaluation time: {c['elapsed_seconds']:.4f} seconds",
        f"- Estimated energy: {c['estimated_total_energy_kwh']:.10f} kWh",
        f"- Estimated emissions: {c['estimated_emissions_kgco2e']:.10f} kgCO2e",
        "",
        "The carbon estimate is approximate and depends on hardware, utilization, and grid factor assumptions. For publication, rerun on your own laptop and report the settings.",
    ])
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="/mnt/data/frugalagentbench_train.csv")
    parser.add_argument("--validation", default="/mnt/data/frugalagentbench_validation.csv")
    parser.add_argument("--test", default="/mnt/data/frugalagentbench_test.csv")
    parser.add_argument("--outdir", default="/mnt/data/frugalrouter_research_model")
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--cpu-power-watts", type=float, default=65.0, help="Assumed CPU package/TDP watts for footprint estimate")
    parser.add_argument("--ram-power-watts-per-gb", type=float, default=0.375, help="Approximate RAM watts per GB")
    parser.add_argument("--grid-factor-kgco2-per-kwh", type=float, default=0.7, help="Location-specific electricity emission factor; replace for your region")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tracker = LightweightEnergyTracker(
        cpu_power_watts=args.cpu_power_watts,
        ram_power_watts_per_gb=args.ram_power_watts_per_gb,
        grid_factor=args.grid_factor_kgco2_per_kwh,
    )
    tracker.start()

    train_df = pd.read_csv(args.train)
    val_df = pd.read_csv(args.validation)
    test_df = pd.read_csv(args.test)
    for df in (train_df, val_df, test_df):
        df["text"] = df["text"].fillna("").astype(str)

    metrics: Dict = {
        "dataset": {
            "train_file": str(Path(args.train)),
            "validation_file": str(Path(args.validation)),
            "test_file": str(Path(args.test)),
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
        "hardware_software": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "memory_total_gb": psutil.virtual_memory().total / (1024 ** 3),
            "sklearn_model": "TfidfVectorizer + LinearSVC",
            "max_features": args.max_features,
        },
        "models": [],
    }

    for label in LABEL_COLUMNS:
        metrics["models"].append(train_one(label, train_df, val_df, test_df, outdir, args.max_features))
        tracker.sample()

    route_model = joblib.load(outdir / "frugalrouter_route_tfidf_linearsvc.joblib")
    metrics["route_safety_metrics"] = route_safety_metrics(route_model, test_df)
    metrics["latency_metrics_route_model"] = latency_metrics(route_model, test_df)
    tracker.sample()

    carbon = tracker.stop()
    metrics["carbon_estimate"] = asdict(carbon)

    with open(outdir / "metrics_full.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    rows = []
    for item in metrics["models"]:
        rows.append({
            "label": item["label"],
            "validation_accuracy": item["validation"]["accuracy"],
            "validation_macro_f1": item["validation"]["macro_f1"],
            "test_accuracy": item["test"]["accuracy"],
            "test_macro_f1": item["test"]["macro_f1"],
            "test_weighted_f1": item["test"]["weighted_f1"],
            "training_seconds": item["training_seconds"],
            "model_file_size_mb": item["model_file_size_mb"],
            "model_file": item["model_file"],
        })
    pd.DataFrame(rows).to_csv(outdir / "metrics_summary.csv", index=False)
    pd.DataFrame([metrics["route_safety_metrics"]]).to_csv(outdir / "route_safety_metrics.csv", index=False)
    pd.DataFrame([metrics["latency_metrics_route_model"]]).to_csv(outdir / "latency_metrics.csv", index=False)
    pd.DataFrame([metrics["carbon_estimate"]]).to_csv(outdir / "carbon_footprint_report.csv", index=False)

    write_inference_script(outdir)
    write_readme(outdir, metrics)

    print("\nSaved files to:", outdir)
    print("\nRoute safety metrics:")
    print(json.dumps(metrics["route_safety_metrics"], indent=2))
    print("\nCarbon estimate:")
    print(json.dumps(metrics["carbon_estimate"], indent=2))


if __name__ == "__main__":
    main()
