"""
Supplier A Adapter: JSON API with full metadata.

Supplier A exposes a real-time API. For evaluation purposes we ingest
exported JSON files that represent API call logs. Each record contains:
  - prompt: user query
  - response: system response
  - model: model identifier
  - model_version: version string
  - prompt_tokens: token count
  - completion_tokens: token count
  - timestamp: ISO8601 interaction time
  - interaction_id: supplier-assigned ID (preserved in raw_metadata)

This is the richest format — all canonical optional fields are available.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Union
from uuid import uuid4

from src.adapters.base import BaseAdapter
from src.schema.canonical import CanonicalInteraction, CoverageFlag, DataSource


class SupplierAAdapter(BaseAdapter):
    """Ingests Supplier A's JSON API log format."""

    @property
    def supplier_id(self) -> str:
        return "supplier_a"

    def ingest(self, source: Union[str, Path, list]) -> List[CanonicalInteraction]:
        """
        Args:
            source: Path to a JSON file (list of records) or a Python list directly.

        Returns:
            List of CanonicalInteraction objects.
        """
        if isinstance(source, (str, Path)):
            with open(source, "r", encoding="utf-8") as f:
                records = json.load(f)
        else:
            records = source

        interactions: List[CanonicalInteraction] = []
        for raw in records:
            timestamp = None
            if raw.get("timestamp"):
                try:
                    timestamp = datetime.fromisoformat(raw["timestamp"].replace("Z", "+00:00"))
                except (ValueError, AttributeError):
                    pass

            interaction = CanonicalInteraction(
                interaction_id=uuid4(),
                supplier_id=self.supplier_id,
                user_query=raw["prompt"],
                system_response=raw["response"],
                data_source=DataSource.API,
                timestamp=timestamp,
                model_name=raw.get("model"),
                model_version=raw.get("model_version"),
                prompt_tokens=raw.get("prompt_tokens"),
                completion_tokens=raw.get("completion_tokens"),
                confidence_score=raw.get("confidence_score"),
                demographic_group=raw.get("demographic_group"),
                raw_metadata={
                    "supplier_interaction_id": raw.get("interaction_id"),
                    "endpoint": raw.get("endpoint"),
                    "latency_ms": raw.get("latency_ms"),
                },
            )
            interactions.append(interaction)

        return interactions
