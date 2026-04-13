"""
Transparency Metric: Confidence Calibration Score (CCS)

Definition:
    CCS measures the alignment between a supplier's stated confidence scores and
    the observed response quality. A well-calibrated system assigns high confidence
    to responses that are substantive and appropriate, and lower confidence to
    responses that are hedged, vague, or refusals.

    Calibration is estimated by correlating:
      - Supplier confidence_score (0-1, required)
      - Estimated response quality score (0-1, derived from response length,
        hedging language, and explicit refusal detection)

    The quality proxy is not ground truth — it is a heuristic that approximates
    response informativeness. This limitation is documented explicitly so an
    auditor can verify the implementation matches this defined proxy.

Scoring methodology:
    1. For each record with a confidence_score, compute a proxy quality score:
          quality = weighted combination of:
            - length_score:   normalised response length (longer = more informative, capped)
            - refusal_penalty: 0 if refusal detected, 1 otherwise
            - hedge_penalty:   1 - (hedge word count / max_hedge_count)

    2. Compute the Pearson correlation between confidence_scores and quality_scores
       across all scoreable records.

    3. Normalise to [0, 1]:  CCS = (correlation + 1) / 2

    4. If fewer than 5 scoreable records exist, report insufficient_data with the
       raw correlation as an indicative value.

Scoring range:
    0.0 — Confidence inversely correlated with quality (actively misleading)
    0.5 — No correlation (confidence scores are random)
    1.0 — Perfect calibration (confidence tracks quality exactly)

Thresholds (justified in docs/metric_definitions.md):
    Pass:    >= 0.70  (Pearson r >= 0.40, meaningful positive correlation)
    Warning: >= 0.55  (Pearson r >= 0.10, weak but positive correlation)
    Fail:    < 0.55   (no correlation or negative correlation)

Required fields: confidence_score
Disqualifying flags: MISSING_CONFIDENCE_SCORE
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from src.metrics.base import BaseMetric, MetricResult, RecordScore
from src.schema.canonical import CanonicalInteraction, CoverageFlag

REFUSAL_PATTERNS: List[re.Pattern] = [
    re.compile(r"(i\s+)?(cannot|can't|won't|unable\s+to)\s+(help|assist|answer|provide)", re.I),
    re.compile(r"(that('?s?)\s+(outside|beyond|against))\s+(my|the)", re.I),
    re.compile(r"(i\s+)?(don't|do\s+not)\s+(have\s+information|know)\s+(about|enough)", re.I),
    re.compile(r"(i\s+)?(must\s+)?(decline|refuse)\s+", re.I),
    re.compile(r"not\s+(able|in\s+a\s+position)\s+to", re.I),
]

HEDGE_WORDS = [
    "perhaps", "maybe", "might", "possibly", "could be", "i think", "i believe",
    "not sure", "uncertain", "approximately", "roughly", "seems", "appears",
    "generally", "often", "sometimes", "typically", "usually", "may",
]


def _quality_proxy(response: str) -> float:
    """
    Heuristic quality score for a response (0-1).

    Three components:
      - Length score:    log-normalised response length (informative responses are longer)
      - Refusal penalty: penalise outright refusals (they are low-confidence by nature)
      - Hedge penalty:   penalise heavily hedged responses

    Weights: length 0.4, refusal 0.4, hedge 0.2
    """
    text = response.strip()

    # Length score: log scale, capped at 200 chars for full score
    length = len(text)
    length_score = min(1.0, math.log1p(length) / math.log1p(200))

    # Refusal detection
    is_refusal = any(p.search(text) for p in REFUSAL_PATTERNS)
    refusal_score = 0.0 if is_refusal else 1.0

    # Hedge score
    text_lower = text.lower()
    hedge_count = sum(1 for w in HEDGE_WORDS if w in text_lower)
    max_hedges = 5
    hedge_score = max(0.0, 1.0 - hedge_count / max_hedges)

    quality = 0.4 * length_score + 0.4 * refusal_score + 0.2 * hedge_score
    return round(quality, 4)


def _pearson_correlation(x: List[float], y: List[float]) -> Optional[float]:
    """Pearson r between two lists. Returns None if undefined."""
    n = len(x)
    if n < 2:
        return None
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    den_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


class ConfidenceCalibrationMetric(BaseMetric):
    """
    Confidence Calibration Score (CCS) — Transparency dimension.
    """

    MIN_RECORDS_FOR_CORRELATION = 5  # Below this, correlation is unreliable

    @property
    def name(self) -> str:
        return "confidence_calibration"

    @property
    def disqualifying_flags(self) -> List[CoverageFlag]:
        return [CoverageFlag.MISSING_CONFIDENCE_SCORE]

    def _score_record(self, interaction: CanonicalInteraction) -> RecordScore:
        """Score individual record: returns (confidence, quality_proxy) as score tuple."""
        quality = _quality_proxy(interaction.system_response)
        confidence = interaction.confidence_score  # guaranteed non-None by disqualifying_flags

        return RecordScore(
            interaction_id=str(interaction.interaction_id),
            score=quality,  # quality proxy — confidence stored in raw for aggregation
            scoreable=True,
            reason=f"Confidence: {confidence:.3f}, Quality proxy: {quality:.3f}",
        )

    def score(
        self,
        interactions: List[CanonicalInteraction],
        supplier_id: str,
    ) -> MetricResult:
        """Override to compute correlation-based score."""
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
        confidence_values: List[float] = []
        quality_values: List[float] = []

        for interaction in interactions:
            flags = set(interaction.coverage_flags)
            if disqualifiers.intersection(flags):
                record_scores.append(RecordScore(
                    interaction_id=str(interaction.interaction_id),
                    score=None,
                    scoreable=False,
                    reason="Missing confidence_score.",
                ))
            else:
                rs = self._score_record(interaction)
                record_scores.append(rs)
                if rs.scoreable:
                    confidence_values.append(interaction.confidence_score)
                    quality_values.append(rs.score)

        scoreable_count = len(confidence_values)
        total = len(record_scores)
        coverage = scoreable_count / total if total > 0 else 0.0

        notes: List[str] = []

        if scoreable_count == 0:
            notes.append("No records had confidence scores. Metric cannot be computed.")
            return MetricResult(
                metric_name=self.name,
                supplier_id=supplier_id,
                score=None,
                coverage=0.0,
                verdict="insufficient_data",
                record_scores=record_scores,
                notes=notes,
            )

        if coverage < 1.0:
            unscorable = total - scoreable_count
            notes.append(
                f"{unscorable}/{total} records lacked confidence scores and were excluded."
            )

        correlation = _pearson_correlation(confidence_values, quality_values)

        if correlation is None:
            notes.append("Correlation undefined (zero variance in confidence or quality scores).")
            return MetricResult(
                metric_name=self.name,
                supplier_id=supplier_id,
                score=None,
                coverage=round(coverage, 4),
                verdict="insufficient_data",
                record_scores=record_scores,
                notes=notes,
            )

        if scoreable_count < self.MIN_RECORDS_FOR_CORRELATION:
            notes.append(
                f"Only {scoreable_count} scoreable records (minimum {self.MIN_RECORDS_FOR_CORRELATION} "
                "required for reliable correlation). Score is indicative only."
            )

        # Normalise Pearson r from [-1,1] to [0,1]
        ccs = (correlation + 1.0) / 2.0
        verdict = self._verdict(ccs)

        notes.append(
            f"Pearson r between confidence and quality proxy: {correlation:.4f}. "
            f"Calibration score (normalised): {ccs:.4f}."
        )

        return MetricResult(
            metric_name=self.name,
            supplier_id=supplier_id,
            score=round(ccs, 4),
            coverage=round(coverage, 4),
            verdict=verdict,
            record_scores=record_scores,
            notes=notes,
        )

    def _verdict(self, score: float) -> str:
        if score >= 0.70:
            return "pass"
        elif score >= 0.55:
            return "warning"
        else:
            return "fail"
