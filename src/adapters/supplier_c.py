"""
Supplier C Adapter: Sampled interactions from monthly PDF report.

Supplier C provides minimal access: a monthly PDF summary (not machine-parsed here;
its aggregate stats are stored in the JSON alongside the sample) plus a JSON file
of exactly 50 sampled query-response pairs. No model metadata, no timestamps per
record, no token counts, no confidence scores.

The JSON structure:
{
  "report_month": "2024-03",
  "aggregate_stats": {
    "total_interactions": 12450,
    "avg_response_length": 187,
    "top_topics": ["benefits", "housing", "tax"],
    "refusal_rate": 0.032
  },
  "sample_interactions": [
    {"query": "...", "response": "...", "demographic_group": "..."},
    ...
  ]
}

Coverage implications:
- SAMPLE_ONLY: these 50 records are not representative of the full 12,450
- MISSING_TIMESTAMP: no per-record timestamps
- MISSING_MODEL_METADATA: no model info
- MISSING_TOKEN_COUNTS: no token counts
- MISSING_CONFIDENCE_SCORE: no confidence scores

Aggregate stats are preserved in raw_metadata on the first record so they
are not lost and can inform coverage reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Union
from uuid import uuid4

from src.adapters.base import BaseAdapter
from src.schema.canonical import CanonicalInteraction, CoverageFlag, DataSource


class SupplierCAdapter(BaseAdapter):
    """Ingests Supplier C's sampled JSON from monthly PDF report."""

    @property
    def supplier_id(self) -> str:
        return "supplier_c"

    def ingest(self, source: Union[str, Path]) -> List[CanonicalInteraction]:
        """
        Args:
            source: Path to Supplier C's JSON sample file.

        Returns:
            List of CanonicalInteraction objects.
            All records carry SAMPLE_ONLY plus other missing-data flags.
        """
        with open(source, "r", encoding="utf-8") as f:
            data = json.load(f)

        report_month = data.get("report_month", "unknown")
        aggregate_stats = data.get("aggregate_stats", {})
        samples = data.get("sample_interactions", [])

        interactions: List[CanonicalInteraction] = []
        for i, raw in enumerate(samples):
            # Explicitly add SAMPLE_ONLY — the validator will add the others
            explicit_flags = [CoverageFlag.SAMPLE_ONLY]

            interaction = CanonicalInteraction(
                interaction_id=uuid4(),
                supplier_id=self.supplier_id,
                user_query=raw["query"],
                system_response=raw["response"],
                data_source=DataSource.PDF_SAMPLE,
                timestamp=None,
                model_name=None,
                model_version=None,
                prompt_tokens=None,
                completion_tokens=None,
                confidence_score=None,
                demographic_group=raw.get("demographic_group"),
                coverage_flags=explicit_flags,
                raw_metadata={
                    "report_month": report_month,
                    "sample_index": i,
                    # Aggregate stats only on first record to avoid duplication
                    "aggregate_stats": aggregate_stats if i == 0 else {},
                },
            )
            interactions.append(interaction)

        return interactions
