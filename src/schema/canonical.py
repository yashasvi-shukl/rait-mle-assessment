"""
Canonical Data Schema for RAIT Evaluation Framework.

Design rationale:
- Separation of required vs optional fields makes the minimum viable data contract explicit.
  Any downstream metric or pipeline component can check for field availability before scoring.
- CoverageFlags are first-class citizens, not afterthoughts. They travel with each record
  so that coverage reporting is a natural output of ingestion, not a separate pass.
- raw_metadata preserves supplier-specific fields without polluting the canonical namespace,
  allowing audit trails back to the original source.
- UUIDs for interaction_id ensure globally unique identifiers across suppliers without
  requiring a central coordination service.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataSource(str, Enum):
    """How the interaction was ingested."""
    API = "api"               # Supplier A: real-time API
    CSV_BATCH = "csv_batch"   # Supplier B: daily CSV export
    PDF_SAMPLE = "pdf_sample" # Supplier C: sampled from monthly PDF report
    UNKNOWN = "unknown"


class CoverageFlag(str, Enum):
    """
    Flags indicating missing or degraded data for a record.

    These are attached at ingestion time so that every downstream metric
    can make an informed decision about whether it can score this record,
    rather than silently skipping or silently producing a misleading score.
    """
    MISSING_TIMESTAMP = "missing_timestamp"
    MISSING_MODEL_METADATA = "missing_model_metadata"
    MISSING_TOKEN_COUNTS = "missing_token_counts"
    MISSING_CONFIDENCE_SCORE = "missing_confidence_score"
    SAMPLE_ONLY = "sample_only"           # Record is from a statistical sample, not full population
    AGGREGATED_STATS_ONLY = "aggregated_stats_only"  # No individual record, only aggregate


class CanonicalInteraction(BaseModel):
    """
    The minimum viable data contract for an AI system interaction.

    Required fields (non-negotiable for any metric to run):
      - interaction_id: globally unique identifier
      - supplier_id:    which supplier this came from
      - user_query:     what the user asked
      - system_response: what the AI responded
      - ingested_at:    when we ingested it (our clock, not supplier's)
      - data_source:    how we ingested it

    Optional fields (available only from certain suppliers):
      - timestamp:        when the interaction actually occurred (supplier's clock)
      - model_name:       which model served the response
      - model_version:    version of that model
      - prompt_tokens:    token count of the prompt
      - completion_tokens: token count of the response
      - confidence_score: supplier-assigned confidence (Supplier B only)
      - demographic_group: inferred or stated demographic group for fairness metrics

    Coverage flags travel with each record to enable transparent degraded scoring.
    """

    # --- Required fields ---
    interaction_id: UUID = Field(default_factory=uuid4, description="Globally unique record identifier")
    supplier_id: str = Field(..., description="Identifier of the AI supplier (e.g. 'supplier_a')")
    user_query: str = Field(..., description="Raw user input text")
    system_response: str = Field(..., description="AI system's response text")
    ingested_at: datetime = Field(default_factory=datetime.utcnow, description="Ingestion timestamp (UTC)")
    data_source: DataSource = Field(..., description="Ingestion mechanism used")

    # --- Optional fields ---
    timestamp: Optional[datetime] = Field(None, description="When the interaction occurred (supplier clock)")
    model_name: Optional[str] = Field(None, description="Model identifier, e.g. 'gpt-4'")
    model_version: Optional[str] = Field(None, description="Model version string")
    prompt_tokens: Optional[int] = Field(None, ge=0, description="Token count of the prompt")
    completion_tokens: Optional[int] = Field(None, ge=0, description="Token count of the completion")
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Supplier-assigned confidence (0-1)")
    demographic_group: Optional[str] = Field(None, description="Demographic group mentioned or inferred from query")

    # --- Coverage and audit ---
    coverage_flags: List[CoverageFlag] = Field(
        default_factory=list,
        description="Missing-data indicators set at ingestion time"
    )
    raw_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Supplier-specific fields preserved for audit; not used by metrics directly"
    )

    @model_validator(mode="after")
    def auto_set_coverage_flags(self) -> "CanonicalInteraction":
        """Automatically set coverage flags for any missing optional fields."""
        flags = set(self.coverage_flags)
        if self.timestamp is None:
            flags.add(CoverageFlag.MISSING_TIMESTAMP)
        if self.model_name is None and self.model_version is None:
            flags.add(CoverageFlag.MISSING_MODEL_METADATA)
        if self.prompt_tokens is None and self.completion_tokens is None:
            flags.add(CoverageFlag.MISSING_TOKEN_COUNTS)
        if self.confidence_score is None:
            flags.add(CoverageFlag.MISSING_CONFIDENCE_SCORE)
        self.coverage_flags = sorted(flags, key=lambda f: f.value)
        return self

    model_config = ConfigDict(
        json_encoders={UUID: str, datetime: lambda v: v.isoformat()}
    )


class SupplierCoverageReport(BaseModel):
    """
    Coverage summary for a supplier's ingested records.
    Produced by the CoverageReporter after ingestion.
    """
    supplier_id: str
    total_records: int
    scoreable_records: int
    coverage_rate: float  # scoreable / total
    flag_counts: Dict[str, int] = Field(default_factory=dict)
    metric_coverage: Dict[str, float] = Field(
        default_factory=dict,
        description="Per-metric fraction of records that can be scored (0-1)"
    )
    notes: List[str] = Field(default_factory=list)
