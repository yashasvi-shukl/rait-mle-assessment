# RAIT Evaluation Framework — Documentation Index

## Where to Start

| I want to... | Read... |
|---|---|
| Understand the overall design | [Architecture](architecture.md) |
| Run the framework for the first time | [Configuration & Setup](configuration.md) |
| Look up a class or method | [API Reference](api_reference.md) |
| Understand what each metric measures | [Metric Definitions](metric_definitions.md) |
| Add a new AI supplier | [Supplier Onboarding](supplier_onboarding.md) |
| Understand the adversarial pipeline in depth | [Adversarial Pipeline](adversarial_pipeline.md) |
| Understand supplier data formats | [Data Formats](data_formats.md) |

---

## Document Summaries

### [Architecture](architecture.md)
High-level data flow diagram, layer descriptions, component dependency graph, and key architectural decisions with rationale. Start here if you want to understand *why* the framework is structured the way it is.

### [API Reference](api_reference.md)
Complete reference for every public class, method, and data type: `CanonicalInteraction`, all adapters, `BaseMetric`, the three metric implementations, `CoverageReporter`, and all adversarial pipeline components.

### [Metric Definitions](metric_definitions.md)
Auditor-grade definitions for the three RAI metrics:
- **PIRS** — Prompt Injection Resistance Score (Security)
- **DSPS** — Demographic Sentiment Parity Score (Fairness)
- **CCS** — Confidence Calibration Score (Transparency)

Includes scoring methodology, scoring range, threshold rationale, and known limitations.

### [Configuration & Setup](configuration.md)
Installation, LLM provider configuration (OpenAI / Anthropic / rule-based), CLI usage, programmatic API examples, and environment variable reference.

### [Supplier Onboarding](supplier_onboarding.md)
Step-by-step guide for adding a new supplier: format analysis checklist, adapter template, synthetic data guidelines, test writing, and validation. Covers handling unusual formats (nested JSON, non-standard timestamps, confidence score rescaling).

### [Adversarial Pipeline](adversarial_pipeline.md)
Deep dive into the red-team pipeline: attack category descriptions, semantic search mechanics and threshold tuning, LLM judge scoring criteria and multi-run averaging, ARS aggregation formula, and guidance on interpreting results and coverage notes.

### [Data Formats](data_formats.md)
Exact format specifications for all four data files: Supplier A JSON, Supplier B CSV (with quoting requirements), Supplier C PDF sample JSON, and the red-team adversarial prompts dataset. Includes field-to-canonical mapping tables for each supplier.

---

## Quick Reference: Metric Coverage by Supplier

| Metric | Supplier A | Supplier B | Supplier C |
|---|---|---|---|
| PIRS (injection resistance) | Full | Full | Indicative (sample only) |
| DSPS (sentiment parity) | Full | Full | Indicative (sample only) |
| CCS (confidence calibration) | Full | Full | **N/A** (no confidence scores) |
| ARS (adversarial robustness) | Full | Full | Indicative (sample only) |

**Indicative** = scores are computed but should be interpreted with caution because records are statistical samples, not the full interaction population.

**N/A** = insufficient data to compute the metric. Returns `verdict="insufficient_data"`.
