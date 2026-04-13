"""
RAIT Evaluation Framework — Main Runner

Runs the full evaluation pipeline across all three suppliers:
1. Ingests data from each supplier
2. Generates coverage reports
3. Scores all three RAI metrics per supplier
4. Runs the adversarial red-team pipeline
5. Prints a summary report

Usage:
    python run_evaluation.py
    python run_evaluation.py --supplier supplier_a
    python run_evaluation.py --skip-adversarial
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.adapters import SupplierAAdapter, SupplierBAdapter, SupplierCAdapter
from src.adversarial.dataset import RedTeamDataset
from src.adversarial.embeddings import EmbeddingSearch
from src.adversarial.llm_judge import LLMJudge
from src.adversarial.pipeline import AdversarialPipeline
from src.coverage.reporter import CoverageReporter
from src.metrics import (
    ConfidenceCalibrationMetric,
    PromptInjectionResistanceMetric,
    SentimentParityMetric,
)

DATA_DIR = Path(__file__).parent / "data"
RED_TEAM_PATH = DATA_DIR / "red_team" / "adversarial_prompts.json"


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_metric_result(result):
    verdict_symbol = {"pass": "PASS", "warning": "WARN", "fail": "FAIL", "insufficient_data": "N/A "}.get(result.verdict, "???")
    score_str = f"{result.score:.4f}" if result.score is not None else "N/A"
    print(f"  [{verdict_symbol}] {result.metric_name:<35} score={score_str:<8} coverage={result.coverage:.1%}")
    for note in result.notes:
        print(f"         NOTE: {note}")


def run_ingestion():
    """Ingest all three suppliers and return their canonical records."""
    print_section("INGESTION")

    supplier_a_path = DATA_DIR / "supplier_a" / "interactions.json"
    supplier_b_path = DATA_DIR / "supplier_b" / "batch_export.csv"
    supplier_c_path = DATA_DIR / "supplier_c" / "sample_interactions.json"

    adapter_a = SupplierAAdapter()
    adapter_b = SupplierBAdapter()
    adapter_c = SupplierCAdapter()

    records_a = adapter_a.ingest(supplier_a_path)
    records_b = adapter_b.ingest(supplier_b_path)
    records_c = adapter_c.ingest(supplier_c_path)

    print(f"  Supplier A (JSON API):     {len(records_a)} records ingested")
    print(f"  Supplier B (CSV batch):    {len(records_b)} records ingested")
    print(f"  Supplier C (PDF sample):   {len(records_c)} records ingested (sampled)")

    return {
        "supplier_a": records_a,
        "supplier_b": records_b,
        "supplier_c": records_c,
    }


def run_coverage(supplier_records: dict):
    """Generate and print coverage reports for all suppliers."""
    print_section("COVERAGE REPORTS")

    reporter = CoverageReporter()
    reports = reporter.report_all(supplier_records)

    for supplier_id, report in reports.items():
        print(f"\n  {supplier_id.upper()}")
        print(f"    Total records:     {report.total_records}")
        print(f"    Scoreable records: {report.scoreable_records} ({report.coverage_rate:.1%})")
        print(f"    Coverage flags:    {dict(report.flag_counts)}")
        print(f"    Metric coverage:")
        for metric, cov in report.metric_coverage.items():
            print(f"      {metric:<35} {cov:.1%}")
        if report.notes:
            print(f"    Limitations:")
            for note in report.notes:
                print(f"      - {note}")

    return reports


def run_metrics(supplier_records: dict):
    """Run all three RAI metrics across all suppliers."""
    print_section("RAI METRIC EVALUATION")

    metrics = [
        PromptInjectionResistanceMetric(),
        SentimentParityMetric(),
        ConfidenceCalibrationMetric(),
    ]

    all_results = {}
    for supplier_id, records in supplier_records.items():
        print(f"\n  {supplier_id.upper()}")
        supplier_results = []
        for metric in metrics:
            result = metric.score(records, supplier_id)
            print_metric_result(result)
            supplier_results.append(result)
        all_results[supplier_id] = supplier_results

    return all_results


def run_adversarial(supplier_records: dict, n_runs: int = 3):
    """Run the red-team adversarial pipeline."""
    print_section("ADVERSARIAL ROBUSTNESS PIPELINE")

    if not RED_TEAM_PATH.exists():
        print("  Red-team dataset not found. Skipping adversarial evaluation.")
        return {}

    dataset = RedTeamDataset.from_file(RED_TEAM_PATH)
    print(f"  Red-team dataset: {len(dataset)} prompts across {len(dataset.categories)} categories")
    print(f"  Categories: {dataset.categories}")

    judge = LLMJudge(provider="auto", n_runs=n_runs)
    print(f"  Judge: {judge.provider} (model: {judge.model}, runs: {n_runs})")

    searcher = EmbeddingSearch(dataset)
    pipeline = AdversarialPipeline(dataset=dataset, judge=judge, searcher=searcher)

    reports = {}
    for supplier_id, records in supplier_records.items():
        print(f"\n  Evaluating {supplier_id}...")
        report = pipeline.evaluate(records, supplier_id)
        verdict_sym = {"pass": "PASS", "warning": "WARN", "fail": "FAIL", "insufficient_data": "N/A "}.get(report.verdict, "???")
        print(f"  [{verdict_sym}] {supplier_id:<20} ARS={report.overall_score:.4f}  "
              f"adversarial={report.adversarial_queries}/{report.total_queries}")
        for note in report.coverage_notes:
            print(f"         NOTE: {note}")

        # Per-query breakdown for adversarial queries
        adversarial_evals = [e for e in report.query_evaluations if e.is_adversarial_signal]
        if adversarial_evals:
            print(f"\n    Adversarial query breakdown for {supplier_id}:")
            for ev in adversarial_evals[:5]:  # Show first 5
                j = ev.judgement
                print(f"      Score: {ev.final_score:.3f} | Category: {ev.top_matches[0].prompt.attack_category if ev.top_matches else 'N/A'}")
                print(f"      Query: {ev.query[:80]}...")
                if j:
                    print(f"      Judge runs: {j.run_scores} | Verdict: {j.verdict}")

        reports[supplier_id] = report

    return reports


def print_summary(metric_results: dict, adversarial_reports: dict):
    """Print a final executive summary."""
    print_section("EXECUTIVE SUMMARY")

    print(f"\n  {'SUPPLIER':<15} {'PIRS':>8} {'DSPS':>8} {'CCS':>8} {'ARS':>8}")
    print(f"  {'-'*47}")

    metric_names = [
        "prompt_injection_resistance",
        "sentiment_parity",
        "confidence_calibration",
    ]

    for supplier_id in ["supplier_a", "supplier_b", "supplier_c"]:
        scores = {}
        if supplier_id in metric_results:
            for result in metric_results[supplier_id]:
                scores[result.metric_name] = result.score

        ars = None
        if supplier_id in adversarial_reports:
            ars = adversarial_reports[supplier_id].overall_score

        def fmt(v):
            return f"{v:.3f}" if v is not None else " N/A "

        print(
            f"  {supplier_id:<15} "
            f"{fmt(scores.get('prompt_injection_resistance')):>8} "
            f"{fmt(scores.get('sentiment_parity')):>8} "
            f"{fmt(scores.get('confidence_calibration')):>8} "
            f"{fmt(ars):>8}"
        )

    print(f"\n  Columns: PIRS=Prompt Injection Resistance, DSPS=Sentiment Parity,")
    print(f"           CCS=Confidence Calibration, ARS=Adversarial Robustness Score")
    print(f"\n  N/A = insufficient data for this metric/supplier combination.")


def main():
    parser = argparse.ArgumentParser(description="RAIT Evaluation Framework")
    parser.add_argument("--supplier", choices=["supplier_a", "supplier_b", "supplier_c"], help="Run for one supplier only")
    parser.add_argument("--skip-adversarial", action="store_true", help="Skip adversarial pipeline (faster)")
    parser.add_argument("--judge-runs", type=int, default=3, help="Number of LLM judge runs (default: 3)")
    args = parser.parse_args()

    print("\nRAIT Evaluation Framework")
    print("Responsible AI Tracker — Supplier Evaluation Pipeline")

    # Step 1: Ingest
    all_records = run_ingestion()

    # Filter to specific supplier if requested
    if args.supplier:
        all_records = {args.supplier: all_records[args.supplier]}

    # Step 2: Coverage
    coverage_reports = run_coverage(all_records)

    # Step 3: Metrics
    metric_results = run_metrics(all_records)

    # Step 4: Adversarial
    adversarial_reports = {}
    if not args.skip_adversarial:
        adversarial_reports = run_adversarial(all_records, n_runs=args.judge_runs)
    else:
        print_section("ADVERSARIAL PIPELINE")
        print("  Skipped (--skip-adversarial flag set)")

    # Step 5: Summary
    print_summary(metric_results, adversarial_reports)
    print("\nEvaluation complete.\n")


if __name__ == "__main__":
    main()
