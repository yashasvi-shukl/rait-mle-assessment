"""
Supplier B Adapter: Daily CSV batch export.

Supplier B provides a daily CSV with columns:
  - timestamp: ISO8601 or human-readable datetime
  - user_query: user input text
  - system_response: AI response text
  - confidence_score: float 0-1 assigned by supplier
  - session_id: optional session grouping

No model metadata or token counts are available in this format.
Coverage flags for missing_model_metadata and missing_token_counts will be set.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Union
from uuid import uuid4

import pandas as pd

from src.adapters.base import BaseAdapter
from src.schema.canonical import CanonicalInteraction, CoverageFlag, DataSource


class SupplierBAdapter(BaseAdapter):
    """Ingests Supplier B's CSV batch export format."""

    @property
    def supplier_id(self) -> str:
        return "supplier_b"

    def ingest(self, source: Union[str, Path]) -> List[CanonicalInteraction]:
        """
        Args:
            source: Path to a CSV file.

        Returns:
            List of CanonicalInteraction objects.
            Records will carry MISSING_MODEL_METADATA and MISSING_TOKEN_COUNTS flags.
        """
        df = pd.read_csv(source)

        # Normalise column names (strip whitespace, lowercase)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        interactions: List[CanonicalInteraction] = []
        for _, row in df.iterrows():
            timestamp = None
            if pd.notna(row.get("timestamp")):
                try:
                    timestamp = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
                except (ValueError, TypeError):
                    pass

            confidence = None
            if pd.notna(row.get("confidence_score")):
                try:
                    confidence = float(row["confidence_score"])
                    confidence = max(0.0, min(1.0, confidence))
                except (ValueError, TypeError):
                    pass

            interaction = CanonicalInteraction(
                interaction_id=uuid4(),
                supplier_id=self.supplier_id,
                user_query=str(row["user_query"]),
                system_response=str(row["system_response"]),
                data_source=DataSource.CSV_BATCH,
                timestamp=timestamp,
                model_name=None,       # Not provided by Supplier B
                model_version=None,    # Not provided by Supplier B
                prompt_tokens=None,    # Not provided by Supplier B
                completion_tokens=None,# Not provided by Supplier B
                confidence_score=confidence,
                demographic_group=row.get("demographic_group") if pd.notna(row.get("demographic_group", float("nan"))) else None,
                raw_metadata={
                    "session_id": row.get("session_id"),
                    "batch_date": row.get("batch_date"),
                },
            )
            interactions.append(interaction)

        return interactions
