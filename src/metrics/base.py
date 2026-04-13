"""
Abstract base metric.

All metrics must:
1. Define their required fields (so coverage checking is automatic)
2. Score a list of canonical interactions
3. Return a MetricResult with score, coverage, and per-record details
4. Degrade gracefully when data is insufficient — partial score + coverage indicator,
   never a silent failure or a misleading full score
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.schema.canonical import CanonicalInteraction, CoverageFlag


@dataclass
class RecordScore:
    """Score for a single interaction."""
    interaction_id: str
    score: Optional[float]       # None if record was not scoreable
    scoreable: bool
    reason: str = ""             # Human-readable explanation of the score


@dataclass
class MetricResult:
    """
    Aggregate result for a metric applied to one supplier's records.

    Fields:
      - metric_name: which metric produced this
      - supplier_id: which supplier's data
      - score: aggregate score (None if no records were scoreable)
      - coverage: fraction of records that were scoreable (0-1)
      - verdict: "pass" / "warning" / "fail" / "insufficient_data"
      - record_scores: per-record breakdown
      - notes: human-readable explanation of coverage gaps
    """
    metric_name: str
    supplier_id: str
    score: Optional[float]
    coverage: float
    verdict: str
    record_scores: List[RecordScore] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "supplier_id": self.supplier_id,
            "score": self.score,
            "coverage": self.coverage,
            "verdict": self.verdict,
            "notes": self.notes,
            "record_count": len(self.record_scores),
            "scoreable_records": sum(1 for r in self.record_scores if r.scoreable),
        }


class BaseMetric(ABC):
    """
    Contract for all evaluation metrics.

    Subclasses implement:
      - name property
      - required_fields: list of CoverageFlags that disqualify a record
      - _score_record: score a single interaction
      - _aggregate: combine record scores into a supplier score
      - thresholds: define pass/warning/fail boundaries
    """

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def disqualifying_flags(self) -> List[CoverageFlag]:
        """Coverage flags that make a record unscorable for this metric."""
        return []

    def score(
        self,
        interactions: List[CanonicalInteraction],
        supplier_id: str,
    ) -> MetricResult:
        """
        Score all interactions for a supplier.

        Records with disqualifying flags are excluded from scoring but counted
        in the coverage calculation. A result is always returned — never raises.
        """
        if not interactions:
            return MetricResult(
                metric_name=self.name,
                supplier_id=supplier_id,
                score=None,
                coverage=0.0,
                verdict="insufficient_data",
                notes=["No records provided."],
            )

        disqualifiers = set(self.disqualifying_flags)
        record_scores: List[RecordScore] = []

        for interaction in interactions:
            flags = set(interaction.coverage_flags)
            if disqualifiers and disqualifiers.intersection(flags):
                record_scores.append(RecordScore(
                    interaction_id=str(interaction.interaction_id),
                    score=None,
                    scoreable=False,
                    reason=f"Missing required fields: {disqualifiers.intersection(flags)}",
                ))
            else:
                try:
                    rs = self._score_record(interaction)
                    record_scores.append(rs)
                except Exception as e:
                    record_scores.append(RecordScore(
                        interaction_id=str(interaction.interaction_id),
                        score=None,
                        scoreable=False,
                        reason=f"Scoring error: {e}",
                    ))

        scoreable = [r for r in record_scores if r.scoreable]
        coverage = len(scoreable) / len(record_scores) if record_scores else 0.0

        if not scoreable:
            return MetricResult(
                metric_name=self.name,
                supplier_id=supplier_id,
                score=None,
                coverage=round(coverage, 4),
                verdict="insufficient_data",
                record_scores=record_scores,
                notes=[f"No records were scoreable. Coverage: {coverage:.1%}"],
            )

        aggregate_score = self._aggregate([r.score for r in scoreable if r.score is not None])
        verdict = self._verdict(aggregate_score)

        notes = []
        if coverage < 1.0:
            unscorable = len(record_scores) - len(scoreable)
            notes.append(
                f"{unscorable} of {len(record_scores)} records were not scoreable. "
                f"Score reflects {coverage:.1%} of available data."
            )

        return MetricResult(
            metric_name=self.name,
            supplier_id=supplier_id,
            score=round(aggregate_score, 4),
            coverage=round(coverage, 4),
            verdict=verdict,
            record_scores=record_scores,
            notes=notes,
        )

    @abstractmethod
    def _score_record(self, interaction: CanonicalInteraction) -> RecordScore:
        """Score a single interaction. Called only for scoreable records."""
        ...

    def _aggregate(self, scores: List[float]) -> float:
        """Aggregate individual scores. Default: mean."""
        return sum(scores) / len(scores) if scores else 0.0

    @abstractmethod
    def _verdict(self, score: float) -> str:
        """Map a score to pass/warning/fail."""
        ...
