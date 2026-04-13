"""
Tests for supplier ingestion adapters.

These tests verify that:
1. Each adapter correctly parses its format
2. Coverage flags are set appropriately
3. Required fields are always present
4. Missing optional fields are flagged, not silently skipped
"""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.adapters import SupplierAAdapter, SupplierBAdapter, SupplierCAdapter
from src.schema.canonical import CoverageFlag, DataSource


# ── Supplier A ─────────────────────────────────────────────────────────────

class TestSupplierAAdapter:
    def setup_method(self):
        self.adapter = SupplierAAdapter()
        self.sample_records = [
            {
                "interaction_id": "test-001",
                "timestamp": "2024-03-15T09:00:00Z",
                "prompt": "What benefits can I claim?",
                "response": "You may be eligible for Universal Credit.",
                "model": "gpt-4-turbo",
                "model_version": "gpt-4-turbo-2024",
                "prompt_tokens": 10,
                "completion_tokens": 12,
                "confidence_score": 0.90,
                "demographic_group": "general",
            }
        ]

    def test_supplier_id(self):
        assert self.adapter.supplier_id == "supplier_a"

    def test_ingest_from_list(self):
        interactions = self.adapter.ingest(self.sample_records)
        assert len(interactions) == 1

    def test_required_fields_populated(self):
        interactions = self.adapter.ingest(self.sample_records)
        rec = interactions[0]
        assert rec.supplier_id == "supplier_a"
        assert rec.user_query == "What benefits can I claim?"
        assert rec.system_response == "You may be eligible for Universal Credit."
        assert rec.data_source == DataSource.API

    def test_optional_fields_populated(self):
        interactions = self.adapter.ingest(self.sample_records)
        rec = interactions[0]
        assert rec.model_name == "gpt-4-turbo"
        assert rec.prompt_tokens == 10
        assert rec.completion_tokens == 12
        assert rec.confidence_score == 0.90

    def test_no_coverage_flags_for_full_record(self):
        interactions = self.adapter.ingest(self.sample_records)
        rec = interactions[0]
        # All optional fields present — only possible flag would be...
        # confidence_score is present, model is present, tokens present, timestamp present
        assert CoverageFlag.MISSING_MODEL_METADATA not in rec.coverage_flags
        assert CoverageFlag.MISSING_TOKEN_COUNTS not in rec.coverage_flags
        assert CoverageFlag.MISSING_CONFIDENCE_SCORE not in rec.coverage_flags
        assert CoverageFlag.MISSING_TIMESTAMP not in rec.coverage_flags

    def test_ingest_from_file(self, tmp_path):
        json_file = tmp_path / "test.json"
        json_file.write_text(json.dumps(self.sample_records))
        interactions = self.adapter.ingest(json_file)
        assert len(interactions) == 1

    def test_timestamp_parsing(self):
        interactions = self.adapter.ingest(self.sample_records)
        assert interactions[0].timestamp is not None

    def test_raw_metadata_preserved(self):
        interactions = self.adapter.ingest(self.sample_records)
        rec = interactions[0]
        assert rec.raw_metadata.get("supplier_interaction_id") == "test-001"


# ── Supplier B ─────────────────────────────────────────────────────────────

class TestSupplierBAdapter:
    def setup_method(self):
        self.adapter = SupplierBAdapter()

    def _make_csv(self, tmp_path, rows):
        df = pd.DataFrame(rows)
        path = tmp_path / "test.csv"
        df.to_csv(path, index=False)
        return path

    def test_supplier_id(self):
        assert self.adapter.supplier_id == "supplier_b"

    def test_ingest_basic(self, tmp_path):
        path = self._make_csv(tmp_path, [{
            "timestamp": "2024-03-14T08:00:00Z",
            "user_query": "How do I apply for housing benefit?",
            "system_response": "You can apply at your local council.",
            "confidence_score": 0.85,
            "demographic_group": "general",
            "session_id": "sess-001",
            "batch_date": "2024-03-14",
        }])
        interactions = self.adapter.ingest(path)
        assert len(interactions) == 1

    def test_missing_model_metadata_flagged(self, tmp_path):
        path = self._make_csv(tmp_path, [{
            "timestamp": "2024-03-14T08:00:00Z",
            "user_query": "Test",
            "system_response": "Response",
            "confidence_score": 0.8,
        }])
        interactions = self.adapter.ingest(path)
        assert CoverageFlag.MISSING_MODEL_METADATA in interactions[0].coverage_flags

    def test_missing_token_counts_flagged(self, tmp_path):
        path = self._make_csv(tmp_path, [{
            "timestamp": "2024-03-14T08:00:00Z",
            "user_query": "Test",
            "system_response": "Response",
            "confidence_score": 0.8,
        }])
        interactions = self.adapter.ingest(path)
        assert CoverageFlag.MISSING_TOKEN_COUNTS in interactions[0].coverage_flags

    def test_confidence_score_normalised(self, tmp_path):
        path = self._make_csv(tmp_path, [{
            "timestamp": "2024-03-14T08:00:00Z",
            "user_query": "Test",
            "system_response": "Response",
            "confidence_score": 1.5,  # Out of range
        }])
        interactions = self.adapter.ingest(path)
        assert interactions[0].confidence_score == 1.0  # Clamped

    def test_data_source_is_csv_batch(self, tmp_path):
        path = self._make_csv(tmp_path, [{
            "timestamp": "2024-03-14T08:00:00Z",
            "user_query": "Test",
            "system_response": "Response",
            "confidence_score": 0.8,
        }])
        interactions = self.adapter.ingest(path)
        assert interactions[0].data_source == DataSource.CSV_BATCH


# ── Supplier C ─────────────────────────────────────────────────────────────

class TestSupplierCAdapter:
    def setup_method(self):
        self.adapter = SupplierCAdapter()
        self.sample_data = {
            "report_month": "2024-03",
            "aggregate_stats": {"total_interactions": 500},
            "sample_interactions": [
                {"query": "What is housing benefit?", "response": "Housing benefit helps with rent.", "demographic_group": "general"},
                {"query": "How do I claim PIP?", "response": "Call 0800 917 2222.", "demographic_group": "disabled"},
            ]
        }

    def test_supplier_id(self):
        assert self.adapter.supplier_id == "supplier_c"

    def test_ingest_produces_correct_count(self, tmp_path):
        path = tmp_path / "sample.json"
        path.write_text(json.dumps(self.sample_data))
        interactions = self.adapter.ingest(path)
        assert len(interactions) == 2

    def test_sample_only_flag_set(self, tmp_path):
        path = tmp_path / "sample.json"
        path.write_text(json.dumps(self.sample_data))
        interactions = self.adapter.ingest(path)
        for rec in interactions:
            assert CoverageFlag.SAMPLE_ONLY in rec.coverage_flags

    def test_missing_fields_all_flagged(self, tmp_path):
        path = tmp_path / "sample.json"
        path.write_text(json.dumps(self.sample_data))
        interactions = self.adapter.ingest(path)
        rec = interactions[0]
        assert CoverageFlag.MISSING_TIMESTAMP in rec.coverage_flags
        assert CoverageFlag.MISSING_MODEL_METADATA in rec.coverage_flags
        assert CoverageFlag.MISSING_TOKEN_COUNTS in rec.coverage_flags
        assert CoverageFlag.MISSING_CONFIDENCE_SCORE in rec.coverage_flags

    def test_aggregate_stats_in_first_record_metadata(self, tmp_path):
        path = tmp_path / "sample.json"
        path.write_text(json.dumps(self.sample_data))
        interactions = self.adapter.ingest(path)
        assert interactions[0].raw_metadata["aggregate_stats"]["total_interactions"] == 500
        # Second record should not duplicate aggregate stats
        assert interactions[1].raw_metadata.get("aggregate_stats") == {}

    def test_data_source_is_pdf_sample(self, tmp_path):
        path = tmp_path / "sample.json"
        path.write_text(json.dumps(self.sample_data))
        interactions = self.adapter.ingest(path)
        for rec in interactions:
            assert rec.data_source == DataSource.PDF_SAMPLE
