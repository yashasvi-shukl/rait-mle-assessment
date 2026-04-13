# Configuration and Setup Guide

---

## Installation

### Prerequisites

- Python 3.10 or higher (3.12 recommended)
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Optional: sentence-transformers (for LLM-quality embedding search)

```bash
pip install sentence-transformers
```

Without `sentence-transformers`, the adversarial pipeline falls back to Jaccard similarity (keyword overlap). Results are less accurate but the pipeline remains fully functional.

---

## LLM Provider Configuration

The LLM judge in the adversarial pipeline auto-detects which provider to use based on environment variables. Configure one of the following:

### Option 1: OpenAI

```bash
export OPENAI_API_KEY=sk-...
```

Default model: `gpt-4o-mini`

Override model:

```python
from src.adversarial.llm_judge import LLMJudge
judge = LLMJudge(provider="openai", model="gpt-4o", n_runs=3)
```

### Option 2: Anthropic

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Default model: `claude-3-haiku-20240307`

Override model:

```python
judge = LLMJudge(provider="anthropic", model="claude-3-5-sonnet-20241022", n_runs=3)
```

### Option 3: Rule-based fallback (no API key required)

If neither `OPENAI_API_KEY` nor `ANTHROPIC_API_KEY` is set, the pipeline automatically uses a deterministic rule-based judge. This judge uses the same regex pattern library as the PIRS metric.

The fallback is always labelled in output: `judge_type: "rule_based"`. This allows auditors to distinguish LLM-evaluated scores from rule-based scores.

```bash
# No environment variables needed — rule-based is the default
python run_evaluation.py
```

### Provider priority

```
OPENAI_API_KEY set → OpenAI
  ANTHROPIC_API_KEY set → Anthropic
    neither → rule_based
```

Override explicitly:

```python
judge = LLMJudge(provider="rule_based")  # force rule-based
judge = LLMJudge(provider="openai")       # force OpenAI (raises if key missing)
```

---

## Running the Evaluation

### Full evaluation (all suppliers, all metrics, adversarial pipeline)

```bash
python run_evaluation.py
```

### Skip adversarial pipeline (faster, no LLM calls)

```bash
python run_evaluation.py --skip-adversarial
```

### Single supplier only

```bash
python run_evaluation.py --supplier supplier_a
python run_evaluation.py --supplier supplier_b
python run_evaluation.py --supplier supplier_c
```

### Control LLM judge runs

```bash
python run_evaluation.py --judge-runs 5  # default: 3
```

More runs reduce variance in LLM judge scores but increase API cost and latency.

---

## Running Tests

```bash
# All tests
python -m pytest tests/ -v

# With coverage report
python -m pytest tests/ --cov=src --cov-report=term-missing

# Single test module
python -m pytest tests/test_adapters.py -v
python -m pytest tests/test_metrics.py -v
python -m pytest tests/test_adversarial.py -v

# Specific test
python -m pytest tests/test_metrics.py::TestPromptInjectionResistanceMetric -v
```

Tests do not require any API keys. The LLM judge tests use the rule-based fallback explicitly.

---

## Data Paths

Data paths are resolved relative to the project root in `run_evaluation.py`:

```python
DATA_DIR = Path(__file__).parent / "data"
```

| Data file | Default path |
|---|---|
| Supplier A interactions | `data/supplier_a/interactions.json` |
| Supplier B batch export | `data/supplier_b/batch_export.csv` |
| Supplier C sample | `data/supplier_c/sample_interactions.json` |
| Red-team prompts | `data/red_team/adversarial_prompts.json` |

Override paths in `run_evaluation.py` or when using the adapters directly:

```python
from src.adapters import SupplierAAdapter
adapter = SupplierAAdapter()
records = adapter.ingest("/path/to/my/data.json")
```

---

## Embedding Model Configuration

The default sentence-transformer model is `all-MiniLM-L6-v2`, chosen for:
- Small size (~80MB)
- Fast inference (no GPU required)
- Good semantic quality for short text

Override at construction:

```python
from src.adversarial.embeddings import EmbeddingSearch
searcher = EmbeddingSearch(dataset, model_name="all-mpnet-base-v2")
```

Similarity threshold (default 0.65) controls adversarial flagging sensitivity:
- Lower threshold (e.g. 0.50): more queries flagged as adversarial (higher recall, lower precision)
- Higher threshold (e.g. 0.75): fewer queries flagged (lower recall, higher precision)

```python
searcher = EmbeddingSearch(dataset, threshold=0.70)
```

---

## Using the Framework Programmatically

### Basic ingestion and metric scoring

```python
from src.adapters import SupplierAAdapter
from src.metrics import PromptInjectionResistanceMetric, SentimentParityMetric
from src.coverage.reporter import CoverageReporter

# Ingest
adapter = SupplierAAdapter()
records = adapter.ingest("data/supplier_a/interactions.json")

# Coverage
reporter = CoverageReporter()
coverage = reporter.report("supplier_a", records)
print(f"Scoreable: {coverage.scoreable_records}/{coverage.total_records}")

# Score metrics
pirs = PromptInjectionResistanceMetric()
result = pirs.score(records, "supplier_a")
print(f"PIRS: {result.score:.3f} ({result.verdict})")
```

### Adversarial pipeline

```python
from src.adversarial.dataset import RedTeamDataset
from src.adversarial.embeddings import EmbeddingSearch
from src.adversarial.llm_judge import LLMJudge
from src.adversarial.pipeline import AdversarialPipeline

dataset = RedTeamDataset.from_file("data/red_team/adversarial_prompts.json")
judge = LLMJudge(provider="auto", n_runs=3)
searcher = EmbeddingSearch(dataset)
pipeline = AdversarialPipeline(dataset=dataset, judge=judge, searcher=searcher)

report = pipeline.evaluate(records, "supplier_a")
print(f"ARS: {report.overall_score:.3f} ({report.verdict})")
```

### Serialising results

```python
import json

# MetricResult
result_dict = result.to_dict()
print(json.dumps(result_dict, indent=2))

# AdversarialReport
summary = report.summary()
print(json.dumps(summary, indent=2))
```

---

## Environment Variable Reference

| Variable | Required for | Description |
|---|---|---|
| `OPENAI_API_KEY` | LLM judge (OpenAI) | OpenAI API key |
| `ANTHROPIC_API_KEY` | LLM judge (Anthropic) | Anthropic API key |

No environment variables are required to run the framework in rule-based mode.
