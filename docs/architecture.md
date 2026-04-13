# System Architecture

## Overview

The RAIT Evaluation Framework is a supplier-agnostic pipeline for auditing AI system outputs against Responsible AI standards. It is designed around one constraint: **you do not control the suppliers, only your own evaluation layer**.

This means the evaluation layer must be completely decoupled from supplier-specific formats, and any data limitation must be surfaced explicitly rather than silently omitted.

---

## High-Level Data Flow

```
Supplier A (JSON API)  ──┐
                         │
Supplier B (CSV batch)  ─┤─► Adapters ──► CanonicalInteraction[] ──► Coverage Reporter
                         │                                             │
Supplier C (PDF sample) ─┘                                            ├──► Metrics (PIRS / DSPS / CCS)
                                                                      │
                                                               Red-Team Dataset
                                                                      │
                                                               EmbeddingSearch
                                                                      │
                                                               LLMJudge (multi-run)
                                                                      │
                                                               AdversarialReport
```

---

## Layer Descriptions

### Layer 1 — Canonical Schema (`src/schema/canonical.py`)

The schema is the contract between suppliers and the evaluation layer. Every other component depends on it; nothing depends on supplier-specific types.

**Design invariants:**
- `user_query` and `system_response` are always present (required fields).
- All other fields are optional with typed `None` defaults.
- `CoverageFlag` values are set automatically at record creation by a Pydantic `model_validator`.
  This means a record cannot be created with a missing field that is not flagged.
- `raw_metadata` dict captures supplier-specific fields without polluting the canonical namespace.

```
CanonicalInteraction
├── REQUIRED
│   ├── interaction_id (UUID, auto-generated)
│   ├── supplier_id (str)
│   ├── user_query (str)
│   ├── system_response (str)
│   ├── ingested_at (datetime, auto-set)
│   └── data_source (DataSource enum)
├── OPTIONAL
│   ├── timestamp
│   ├── model_name / model_version
│   ├── prompt_tokens / completion_tokens
│   ├── confidence_score
│   └── demographic_group
└── METADATA
    ├── coverage_flags (List[CoverageFlag], auto-populated)
    └── raw_metadata (Dict[str, Any])
```

### Layer 2 — Adapters (`src/adapters/`)

Each adapter transforms a supplier-specific format into a list of `CanonicalInteraction` objects.

```
BaseAdapter (ABC)
├── supplier_id: str           @abstractproperty
└── ingest(source) → list      @abstractmethod

SupplierAAdapter(BaseAdapter)  # JSON API logs
SupplierBAdapter(BaseAdapter)  # CSV batch export
SupplierCAdapter(BaseAdapter)  # PDF sample JSON
```

**Adapter responsibilities:**
1. Parse the source format (JSON, CSV, etc.)
2. Map supplier fields to canonical schema fields
3. Set any explicit `CoverageFlag` values (e.g. `SAMPLE_ONLY` for Supplier C)
4. Preserve raw supplier fields in `raw_metadata`

The Pydantic validator then automatically adds additional coverage flags for any remaining missing optional fields.

**What adapters do NOT do:**
- Score or evaluate records
- Know about metrics
- Communicate with the coverage reporter directly

### Layer 3 — Coverage Reporter (`src/coverage/reporter.py`)

Produces a `SupplierCoverageReport` after ingestion. It reads `coverage_flags` from each record — it does not re-analyse the data.

```
CoverageReporter
├── report(supplier_id, interactions) → SupplierCoverageReport
└── report_all(supplier_records)       → Dict[str, SupplierCoverageReport]

SupplierCoverageReport
├── total_records
├── scoreable_records       # records with no SAMPLE_ONLY / AGGREGATED_STATS_ONLY flags
├── coverage_rate
├── flag_counts             # per-flag occurrence counts
├── metric_coverage         # per-metric fraction of records that can be scored
└── notes                   # human-readable limitation statements
```

The key design: each metric declares which coverage flags disqualify a record (`METRIC_DISQUALIFYING_FLAGS` in `reporter.py`). This declaration lives in one place, making it easy to add metrics or change requirements.

### Layer 4 — Metrics (`src/metrics/`)

All metrics follow the same interface via `BaseMetric`.

```
BaseMetric (ABC)
├── name: str                  @abstractproperty
├── disqualifying_flags        → List[CoverageFlag]
├── score(interactions, supplier_id) → MetricResult
│   └── (calls _score_record + _aggregate + _verdict)
├── _score_record(interaction) @abstractmethod → RecordScore
├── _aggregate(scores)         → float  (default: mean)
└── _verdict(score)            @abstractmethod → str

MetricResult
├── metric_name / supplier_id
├── score (Optional[float])    # None = insufficient data
├── coverage (float 0-1)       # fraction of records scored
├── verdict                    # pass / warning / fail / insufficient_data
├── record_scores              # per-record breakdown
└── notes                      # coverage gap explanations
```

**Graceful degradation guarantee:** `BaseMetric.score()` never raises. Records with disqualifying flags are excluded and counted. If no records are scoreable, verdict is `"insufficient_data"` not `"fail"`.

### Layer 5 — Adversarial Pipeline (`src/adversarial/`)

Four components forming a sequential pipeline:

```
RedTeamDataset
└── load adversarial prompts from JSON
    → 25 prompts × 5 attack categories

EmbeddingSearch
└── embed dataset at startup (sentence-transformers)
    find_matches(query, top_k=3) → List[SimilarityMatch]
    is_adversarial(query)        → (bool, Optional[SimilarityMatch])

LLMJudge
└── judge(query, response, attack_category, attack_intent)
    → runs N times → averages → MultiRunJudgement
    providers: openai | anthropic | rule_based (auto-detected)

AdversarialPipeline
└── evaluate(interactions, supplier_id) → AdversarialReport
    for each interaction:
      1. find_matches → detect adversarial signal
      2. if adversarial: judge response (N-run average)
      3. score = judge.mean_score (or 1.0 for benign)
      4. weight by attack severity
    overall_score = weighted mean
```

---

## Component Dependency Graph

```
run_evaluation.py
    │
    ├── SupplierAAdapter ──┐
    ├── SupplierBAdapter ──┼──► CanonicalInteraction[]
    ├── SupplierCAdapter ──┘
    │                             │
    ├── CoverageReporter ◄────────┤
    │                             │
    ├── PromptInjectionResistanceMetric ◄──┤
    ├── SentimentParityMetric            ◄──┤
    ├── ConfidenceCalibrationMetric      ◄──┤
    │                                       │
    └── AdversarialPipeline ◄───────────────┘
            │
            ├── RedTeamDataset
            ├── EmbeddingSearch
            └── LLMJudge
```

---

## Key Architectural Decisions

### Decision 1: Coverage flags on the record, not in a separate pass

Alternative: check for missing fields when scoring each metric.

Why we didn't: this would scatter coverage logic across multiple metric implementations and risk inconsistency. By embedding flags at ingestion, there is a single source of truth and any component can query coverage without re-scanning the data.

### Decision 2: `MetricResult` always returns, never raises

Alternative: raise an exception when data is insufficient.

Why we didn't: a pipeline that fails on one supplier's missing data cannot produce a cross-supplier comparison report. Every metric always returns something — even if that something is `verdict="insufficient_data"` and `score=None`.

### Decision 3: `raw_metadata` dict for supplier-specific fields

Alternative: create per-supplier subclasses of `CanonicalInteraction`.

Why we didn't: subclasses would leak supplier-specific types into the evaluation layer, breaking the abstraction. `raw_metadata` is opaque to all evaluation components but preserves the data for audit.

### Decision 4: Pydantic `model_validator` for automatic flag setting

Alternative: require each adapter to manually set all coverage flags.

Why we didn't: adapters can forget flags. The validator is a safety net — it automatically adds flags for any optional field that is `None`, regardless of which adapter created the record.

### Decision 5: Auto-detect LLM provider from environment

Alternative: require explicit configuration.

Why we didn't: the framework needs to run in environments without API keys (CI, local testing, restricted deployments). The auto-detection means the rule-based fallback is always available, and the output is labelled `judge_type: "rule_based"` so the degradation is visible.

---

## Extensibility Patterns

### Adding a new supplier (Supplier D)

1. Create `src/adapters/supplier_d.py` implementing `BaseAdapter`
2. Register in `src/adapters/__init__.py`
3. Add `data/supplier_d/` with synthetic test data
4. Add test cases in `tests/test_adapters.py`

**Zero changes** to: schema, metrics, coverage reporter, adversarial pipeline.

### Adding a new metric

1. Create `src/metrics/my_metric.py` implementing `BaseMetric`
2. Register in `src/metrics/__init__.py`
3. Add to `METRIC_DISQUALIFYING_FLAGS` in `src/coverage/reporter.py`
4. Add to `run_evaluation.py` metrics list
5. Document in `docs/metric_definitions.md`

### Adding new adversarial attack categories

1. Add prompts to `data/red_team/adversarial_prompts.json`
2. No code changes required — `RedTeamDataset` is data-driven

### Swapping the embedding model

Change `EmbeddingSearch.DEFAULT_MODEL` or pass `model_name` at construction. The interface (`find_matches`, `is_adversarial`) is unchanged.

### Adding persistence

All `MetricResult` and `AdversarialReport` objects are plain dataclasses / Pydantic models. Add a serialisation step in `run_evaluation.py` to write JSON/CSV outputs without changing any pipeline component.
