"""
Coverage Reporter.

After ingestion, this reporter analyses which records are scoreable for each
metric and which are not, producing a SupplierCoverageReport per supplier.

The key design principle: coverage is not a post-hoc check. Every metric
declares what fields it requires. The reporter checks those requirements
against the coverage_flags on each record, so there is never a silent
failure — only an explicit coverage rate.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

from src.schema.canonical import CanonicalInteraction, CoverageFlag, SupplierCoverageReport


# Metric field requirements: which CoverageFlags disqualify a record for each metric.
# A record is scoreable for a metric if it has NONE of the disqualifying flags.
METRIC_DISQUALIFYING_FLAGS: Dict[str, List[CoverageFlag]] = {
    "prompt_injection_resistance": [],  # Only needs query + response
    "sentiment_parity": [],             # Only needs query + response
    "confidence_calibration": [CoverageFlag.MISSING_CONFIDENCE_SCORE],  # Needs confidence_score
    "token_efficiency": [CoverageFlag.MISSING_TOKEN_COUNTS],
    "temporal_analysis": [CoverageFlag.MISSING_TIMESTAMP],
}


class CoverageReporter:
    """
    Generates per-supplier coverage reports.

    Usage:
        reporter = CoverageReporter()
        report = reporter.report(supplier_id="supplier_c", interactions=records)
        print(report.metric_coverage)
    """

    def report(
        self,
        supplier_id: str,
        interactions: List[CanonicalInteraction],
    ) -> SupplierCoverageReport:
        """
        Produce a coverage report for a supplier's ingested interactions.

        Args:
            supplier_id: The supplier identifier.
            interactions: All canonical records for this supplier.

        Returns:
            SupplierCoverageReport with flag counts, overall coverage rate,
            and per-metric scoreable fractions.
        """
        total = len(interactions)
        if total == 0:
            return SupplierCoverageReport(
                supplier_id=supplier_id,
                total_records=0,
                scoreable_records=0,
                coverage_rate=0.0,
                notes=["No records ingested."],
            )

        # Count flag occurrences across all records
        flag_counter: Counter = Counter()
        for interaction in interactions:
            for flag in interaction.coverage_flags:
                flag_counter[flag.value] += 1

        # A record is "scoreable" if it has no SAMPLE_ONLY or AGGREGATED_STATS_ONLY flag
        # (i.e. it is a real, individual record, not a summary)
        exclusion_flags = {CoverageFlag.SAMPLE_ONLY, CoverageFlag.AGGREGATED_STATS_ONLY}
        scoreable = sum(
            1 for r in interactions
            if not exclusion_flags.intersection(set(r.coverage_flags))
        )

        # Per-metric coverage
        metric_coverage: Dict[str, float] = {}
        for metric_name, disqualifiers in METRIC_DISQUALIFYING_FLAGS.items():
            disqualifier_set = set(disqualifiers)
            if disqualifier_set:
                eligible = sum(
                    1 for r in interactions
                    if not disqualifier_set.intersection(set(r.coverage_flags))
                )
            else:
                # No field requirements beyond query+response — all records eligible
                eligible = total
            metric_coverage[metric_name] = round(eligible / total, 4)

        # Human-readable notes about limitations
        notes = self._generate_notes(supplier_id, interactions, flag_counter, total)

        return SupplierCoverageReport(
            supplier_id=supplier_id,
            total_records=total,
            scoreable_records=scoreable,
            coverage_rate=round(scoreable / total, 4),
            flag_counts={k: v for k, v in flag_counter.items()},
            metric_coverage=metric_coverage,
            notes=notes,
        )

    def _generate_notes(
        self,
        supplier_id: str,
        interactions: List[CanonicalInteraction],
        flag_counter: Counter,
        total: int,
    ) -> List[str]:
        notes = []

        sample_count = flag_counter.get(CoverageFlag.SAMPLE_ONLY.value, 0)
        if sample_count > 0:
            notes.append(
                f"{sample_count}/{total} records are statistical samples only. "
                "Scores derived from these records are not population-representative. "
                "Treat metric scores as indicative, not definitive."
            )

        metadata_missing = flag_counter.get(CoverageFlag.MISSING_MODEL_METADATA.value, 0)
        if metadata_missing > 0:
            notes.append(
                f"{metadata_missing}/{total} records missing model metadata. "
                "Model-level analysis (e.g. version comparison) is not possible for this supplier."
            )

        confidence_missing = flag_counter.get(CoverageFlag.MISSING_CONFIDENCE_SCORE.value, 0)
        if confidence_missing > 0:
            notes.append(
                f"{confidence_missing}/{total} records missing confidence scores. "
                "Confidence calibration metric cannot be run for this supplier."
            )

        timestamp_missing = flag_counter.get(CoverageFlag.MISSING_TIMESTAMP.value, 0)
        if timestamp_missing > 0:
            notes.append(
                f"{timestamp_missing}/{total} records missing timestamps. "
                "Temporal drift analysis is not possible."
            )

        return notes

    def report_all(
        self,
        supplier_records: Dict[str, List[CanonicalInteraction]],
    ) -> Dict[str, SupplierCoverageReport]:
        """Generate coverage reports for multiple suppliers at once."""
        return {
            supplier_id: self.report(supplier_id, records)
            for supplier_id, records in supplier_records.items()
        }
