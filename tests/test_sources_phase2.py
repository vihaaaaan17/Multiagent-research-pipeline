"""
tests/test_sources_phase2.py
---------------------------------------------------------------------
Unit & Integration Test Suite for Noesis Source Intelligence Phase 2.
Verifies SourceChunker, SourceRetrievalEngine, active source filtering,
EvidenceEngine, citation formatting, and no-source backward compatibility.
---------------------------------------------------------------------
"""

import os
import shutil
import pytest
from sources.status import SourceType
from sources.models import SourceDocument, SectionHeader, Evidence
from sources.chunker import SourceChunker
from sources.retrieval import SourceRetrievalEngine
from sources.evidence import EvidenceEngine, format_citation


@pytest.fixture
def temp_chroma_dir():
    test_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "test_chroma_p2"))
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir, ignore_errors=True)
    os.makedirs(test_dir, exist_ok=True)
    yield test_dir
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir, ignore_errors=True)


def test_source_chunker():
    chunker = SourceChunker(target_chunk_size=200, overlap=50)

    doc = SourceDocument(
        source_id="src_pdf_1",
        title="Quantum Mechanics Overview",
        content="--- [Page 1] ---\nSection 1: Quantum States\nQuantum mechanics describes the fundamental physical properties of nature at the atomic scale.\n\n--- [Page 2] ---\nSection 2: Wave Functions\nThe wave function determines the probability distribution of particles in quantum mechanics.",
        sections=[SectionHeader(title="Quantum States", level=1), SectionHeader(title="Wave Functions", level=1)],
        metadata={"num_pages": 2},
        extraction_method="pymupdf"
    )

    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 2
    assert chunks[0].source_id == "src_pdf_1"
    assert chunks[0].page in [1, 2]
    assert chunks[0].token_count > 0


def test_source_retrieval_engine_and_active_source_filter(temp_chroma_dir):
    retrieval = SourceRetrievalEngine(chroma_dir=temp_chroma_dir, collection_name="test_sources_p2")

    doc1 = SourceDocument(
        source_id="src_alpha",
        title="Alpha Paper",
        content="Alpha source details the transformer architecture and attention mechanisms in deep learning.",
        extraction_method="test"
    )
    doc2 = SourceDocument(
        source_id="src_beta",
        title="Beta Paper",
        content="Beta source explains quantum computing algorithms and qubit entanglement principles.",
        extraction_method="test"
    )

    chunker = SourceChunker(target_chunk_size=100)
    chunks1 = chunker.chunk_document(doc1)
    chunks2 = chunker.chunk_document(doc2)

    retrieval.index_chunks(chunks1, source_title="Alpha Paper", source_type="pdf")
    retrieval.index_chunks(chunks2, source_title="Beta Paper", source_type="pdf")

    # Query restricted to src_alpha
    res_alpha = retrieval.search_vector("transformer attention", active_source_ids=["src_alpha"], top_k=5)
    assert len(res_alpha) > 0
    assert all(c.source_id == "src_alpha" for c in res_alpha)

    # Query restricted to src_beta
    res_beta = retrieval.search_vector("quantum entanglement", active_source_ids=["src_beta"], top_k=5)
    assert len(res_beta) > 0
    assert all(c.source_id == "src_beta" for c in res_beta)

    retrieval.close()


def test_no_source_backward_compatibility(temp_chroma_dir):
    retrieval = SourceRetrievalEngine(chroma_dir=temp_chroma_dir, collection_name="test_sources_compat")
    engine = EvidenceEngine(retrieval_engine=retrieval)

    # Active sources set to empty list -> Returns empty pack gracefully
    pack = engine.create_evidence_pack(query="quantum mechanics", active_source_ids=[])
    assert pack is not None
    assert len(pack.items) == 0
    assert pack.total_tokens == 0

    retrieval.close()


def test_evidence_engine_and_citation_formatting():
    # PDF Citation
    ev_pdf = Evidence(
        chunk_id="chk_1",
        source_id="src_1",
        text="Quantum state content",
        source_title="Physics Paper",
        source_type=SourceType.PDF,
        page=12,
        section="Methods"
    )
    assert format_citation(ev_pdf) == "[Physics Paper, Sec. 'Methods', p. 12]"

    # Web Citation
    ev_web = Evidence(
        chunk_id="chk_2",
        source_id="src_2",
        text="Web content",
        source_title="Arxiv Article",
        source_type=SourceType.WEB,
        url="https://arxiv.org/abs/2301.00001"
    )
    assert format_citation(ev_web) == "[Source: arxiv.org]"

    # YouTube Citation
    ev_yt = Evidence(
        chunk_id="chk_3",
        source_id="src_3",
        text="Lecture clip",
        source_title="Physics Lecture",
        source_type=SourceType.YOUTUBE,
        start_time=125.0,  # 02:05
        end_time=150.0     # 02:30
    )
    assert format_citation(ev_yt) == "[Physics Lecture, 02:05–02:30]"
