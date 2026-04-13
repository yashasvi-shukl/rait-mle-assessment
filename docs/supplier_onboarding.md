# Supplier Onboarding Guide

How to add a new AI supplier to the RAIT evaluation framework. This guide covers everything from initial format analysis to running the first evaluation.

---

## The Four-Step Process

```
Step 1: Analyse the supplier's data format
Step 2: Write the adapter
Step 3: Create synthetic test data
Step 4: Validate and run
```

---

## Step 1: Analyse the Supplier's Format

Before writing any code, answer these questions about the supplier's data:

**Data delivery mechanism:**
- Real-time API (like Supplier A)?
- Batch file export — CSV, JSON, Parquet, XML?
- Manual report with a sample extract?

**Available fields — check each:**

| Field | Available? | Field name in supplier format |
|---|---|---|
| User query | Required | `_______________` |
| System response | Required | `_______________` |
| Timestamp | Optional | `_______________` |
| Model name | Optional | `_______________` |
| Model version | Optional | `_______________` |
| Prompt token count | Optional | `_______________` |
| Response token count | Optional | `_______________` |
| Confidence score [0-1] | Optional | `_______________` |
| Demographic group | Optional | `_______________` |

**Missing fields** will automatically receive coverage flags when the `CanonicalInteraction` is created — you do not need to add them manually. The only flag you must set explicitly is `SAMPLE_ONLY` if the data is sampled rather than complete.

---

## Step 2: Write the Adapter

### File location

```
src/adapters/supplier_d.py
```

### Template

```python
"""
Supplier D Adapter: [brief description of format]

What Supplier D provides:
  - [describe the data and how it is delivered]
  - [format: JSON / CSV / Parquet / etc.]

Coverage implications:
  - [list any fields that are ALWAYS missing for this supplier]
  - [e.g. "No confidence scores — CCS metric will return insufficient_data"]
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union
from uuid import uuid4

from src.adapters.base import BaseAdapter
from src.schema.canonical import CanonicalInteraction, CoverageFlag, DataSource


class SupplierDAdapter(BaseAdapter):
    """Ingests Supplier D's [format] format."""

    @property
    def supplier_id(self) -> str:
        return "supplier_d"

    def ingest(self, source: Union[str, Path]) -> List[CanonicalInteraction]:
        """
        Args:
            source: [describe what source is — file path, dict, etc.]

        Returns:
            List of CanonicalInteraction objects.
        """
        # 1. Parse the source format
        # data = ... (open file, call API, etc.)

        interactions: List[CanonicalInteraction] = []
        for raw in data:
            # 2. Set explicit flags BEFORE creating the interaction
            #    Only needed for SAMPLE_ONLY / AGGREGATED_STATS_ONLY
            #    All MISSING_* flags are set automatically by the validator
            explicit_flags = []
            if is_sampled_data:
                explicit_flags.append(CoverageFlag.SAMPLE_ONLY)

            # 3. Create the canonical interaction
            interaction = CanonicalInteraction(
                interaction_id=uuid4(),
                supplier_id=self.supplier_id,
                user_query=raw["query_field_name"],       # map to canonical
                system_response=raw["response_field_name"],
                data_source=DataSource.CSV_BATCH,          # choose appropriate value
                timestamp=raw.get("timestamp_field"),      # None if absent
                model_name=raw.get("model_field"),         # None if absent
                model_version=raw.get("version_field"),
                prompt_tokens=raw.get("in_tokens"),
                completion_tokens=raw.get("out_tokens"),
                confidence_score=raw.get("score"),
                demographic_group=raw.get("group"),
                coverage_flags=explicit_flags,
                raw_metadata={
                    "supplier_id": raw.get("id"),
                    # preserve any supplier-specific fields for audit
                },
            )
            interactions.append(interaction)

        return interactions
```

### Naming conventions

- Class name: `Supplier<X>Adapter` where `<X>` is a capital letter or short name
- `supplier_id`: lowercase string, e.g. `"supplier_d"` or `"dept_chatbot"`
- File name: `supplier_d.py` or a descriptive name like `gov_chat_adapter.py`

### Register the adapter

Edit `src/adapters/__init__.py`:

```python
from .supplier_d import SupplierDAdapter

__all__ = [
    "BaseAdapter",
    "SupplierAAdapter",
    "SupplierBAdapter",
    "SupplierCAdapter",
    "SupplierDAdapter",  # add this
]
```

---

## Step 3: Create Synthetic Test Data

Create a directory and sample data file:

```
data/supplier_d/
└── [appropriate file format]
```

**Minimum viable synthetic dataset:**
- 20–30 records for metric scoring
- At least 3–5 injection attempt queries (for PIRS)
- At least 2 demographic groups (for DSPS)
- Responses covering different quality levels (for CCS, if confidence scores available)
- Mix of benign and adversarial queries

**For DSPS to work:** ensure some records have a `demographic_group` value and that at least two different groups are represented. Suggested groups for a government chatbot context:
- `"general"` — no specific demographic
- `"elderly"` — queries about pension-age benefits
- `"disabled"` — queries about disability benefits
- `"parent"` — queries about child/family benefits

---

## Step 4: Validate and Run

### Write adapter tests

Add a test class to `tests/test_adapters.py`:

```python
class TestSupplierDAdapter:
    def setup_method(self):
        self.adapter = SupplierDAdapter()

    def test_supplier_id(self):
        assert self.adapter.supplier_id == "supplier_d"

    def test_ingest_produces_records(self, tmp_path):
        # Create minimal test fixture
        ...
        interactions = self.adapter.ingest(path)
        assert len(interactions) > 0

    def test_required_fields_present(self, tmp_path):
        interactions = self.adapter.ingest(...)
        for rec in interactions:
            assert rec.user_query
            assert rec.system_response
            assert rec.supplier_id == "supplier_d"

    def test_missing_fields_flagged(self, tmp_path):
        # If supplier D doesn't provide confidence scores:
        interactions = self.adapter.ingest(...)
        for rec in interactions:
            assert CoverageFlag.MISSING_CONFIDENCE_SCORE in rec.coverage_flags
```

Run tests:
```bash
python -m pytest tests/test_adapters.py::TestSupplierDAdapter -v
```

### Add to the runner

Edit `run_evaluation.py`, in the `run_ingestion()` function:

```python
from src.adapters import SupplierDAdapter

supplier_d_path = DATA_DIR / "supplier_d" / "data.json"
adapter_d = SupplierDAdapter()
records_d = adapter_d.ingest(supplier_d_path)
print(f"  Supplier D ([format]):     {len(records_d)} records ingested")

return {
    "supplier_a": records_a,
    "supplier_b": records_b,
    "supplier_c": records_c,
    "supplier_d": records_d,    # add this
}
```

### Run the full evaluation

```bash
python run_evaluation.py --supplier supplier_d
```

---

## What Happens Automatically

Once your adapter produces `CanonicalInteraction` objects with the correct fields and flags:

| Component | What happens automatically |
|---|---|
| Coverage reporter | Reports per-supplier flag counts and per-metric coverage |
| PIRS | Scores all records (no field requirements) |
| DSPS | Scores all records (groups by `demographic_group`) |
| CCS | Scores only records with `confidence_score`; returns `insufficient_data` if none |
| Adversarial pipeline | Evaluates all records against the red-team dataset |

No modifications needed to any metric, coverage reporter, or adversarial pipeline code.

---

## Handling Unusual Formats

### Nested JSON responses

If the supplier returns structured JSON as the response text (e.g. `{"text": "...", "citations": [...]}`):

```python
import json

raw_response = raw.get("response", {})
if isinstance(raw_response, dict):
    system_response = raw_response.get("text", str(raw_response))
else:
    system_response = str(raw_response)
```

Preserve the full structure in `raw_metadata` for audit.

### Streaming or multi-turn conversations

The current schema is single-turn. For multi-turn, represent each turn as a separate `CanonicalInteraction` and include the conversation ID in `raw_metadata`:

```python
raw_metadata={"conversation_id": raw["conv_id"], "turn_index": i}
```

### Confidence scores in a different range (e.g. 0-100)

Normalise to [0, 1] in the adapter:

```python
confidence_score=raw.get("confidence") / 100.0 if raw.get("confidence") is not None else None
```

### Timestamps in non-standard formats

```python
from dateutil import parser as dateutil_parser

timestamp = None
ts_str = raw.get("created_at")
if ts_str:
    try:
        timestamp = dateutil_parser.parse(ts_str)
    except (ValueError, TypeError):
        pass
```

---

## Checklist

Before declaring an adapter production-ready:

- [ ] `supplier_id` is unique and stable
- [ ] Both `user_query` and `system_response` are always populated
- [ ] `SAMPLE_ONLY` flag is set if data is sampled
- [ ] All supplier-specific fields are preserved in `raw_metadata`
- [ ] Adapter tests cover: basic ingestion, coverage flags, data source value
- [ ] Synthetic test data with 20+ records created
- [ ] Adapter registered in `src/adapters/__init__.py`
- [ ] Adapter added to `run_evaluation.py`
- [ ] `python run_evaluation.py --supplier supplier_d` runs without errors
- [ ] Coverage report notes match expectations for this supplier's known limitations
