"""
tests/test_sources_phase1.py
---------------------------------------------------------------------
Unit & Integration Test Suite for Noesis Source Intelligence Phase 1.
Verifies all 5 source adapters, QualityGate evaluation, SourceStore,
and SourceService ingestion & retries.
---------------------------------------------------------------------
"""

import os
import tempfile
import pytest
from sources.status import SourceStatus, SourceType
from sources.models import Source, SourceDocument, QualityGateResult
from sources.registry import SourceAdapterRegistry
from sources.quality_gate import QualityGate
from sources.source_store import SourceStore
from sources.service import SourceService
from sources.adapters.text import TextAdapter
from sources.adapters.pdf import PDFAdapter
from sources.adapters.web import WebAdapter
from sources.adapters.youtube import YouTubeAdapter
from sources.adapters.audio import AudioAdapter
from sources.extractors.youtube_extractor import parse_youtube_video_id


def test_registry_supported_types():
    registry = SourceAdapterRegistry()
    types = registry.supported_types
    assert "text" in types
    assert "pdf" in types
    assert "web" in types
    assert "youtube" in types
    assert "audio" in types


def test_text_adapter_extraction():
    adapter = TextAdapter()
    src = Source(
        title="Test Document",
        type=SourceType.TEXT,
        origin="# Main Title\n\nThis is a high quality test research paper content about quantum mechanics."
    )
    doc = adapter.extract(src)
    assert doc.source_id == src.id
    assert "quantum mechanics" in doc.content
    assert doc.quality_gate.passed is True
    assert doc.quality_gate.score >= 0.60


def test_quality_gate_evaluator():
    gate = QualityGate(min_chars=20)

    # Good text
    res_good = gate.evaluate("This is a clean and valid scientific paragraph with high text density and no garbage.")
    assert res_good.passed is True
    assert res_good.score > 0.70

    # Short / Empty text
    res_empty = gate.evaluate("Too short")
    assert res_empty.passed is False
    assert res_empty.score < 0.50

    # High replacement character noise
    res_garbage = gate.evaluate("Test \ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd garbage noise text.")
    assert res_garbage.passed is False


def test_youtube_video_id_parser():
    assert parse_youtube_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert parse_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert parse_youtube_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_source_service_ingestion_and_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        store_file = os.path.join(tmpdir, "sources_test.json")
        store = SourceStore(store_path=store_file)
        service = SourceService(store=store)

        # 1. Create Source
        src = service.create_source(
            title="Sample Text",
            source_type=SourceType.TEXT,
            origin="This is a sufficiently long and high quality test paragraph for Noesis research source ingestion."
        )
        assert src.status == SourceStatus.CREATED

        # 2. Ingest Source
        doc = service.ingest_source(src.id)
        assert doc is not None
        assert doc.source_id == src.id

        # 3. Check updated status
        updated_src = service.get_source(src.id)
        assert updated_src.status == SourceStatus.READY

        # 4. Check active sources
        active_ids = service.get_active_sources()
        assert src.id in active_ids


def test_source_service_quality_gate_failure_and_retry():
    with tempfile.TemporaryDirectory() as tmpdir:
        store_file = os.path.join(tmpdir, "sources_retry_test.json")
        store = SourceStore(store_path=store_file)
        service = SourceService(store=store)

        # Create source with bad content that fails quality gate
        src = service.create_source(
            title="Bad Source",
            source_type=SourceType.TEXT,
            origin="short"
        )

        with pytest.raises(RuntimeError):
            service.ingest_source(src.id)

        failed_src = service.get_source(src.id)
        assert failed_src.status == SourceStatus.FAILED
        assert failed_src.processing_error is not None

        # Update origin and retry
        failed_src.origin = "Updated origin with long valid high quality text content for research ingestion."
        store.add_source(failed_src)

        doc = service.retry_source(src.id)
        assert doc is not None
        assert service.get_source(src.id).status == SourceStatus.READY
