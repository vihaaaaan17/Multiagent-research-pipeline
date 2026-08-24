"""
tests/test_sources_phase3.py
---------------------------------------------------------------------
Unit & Integration Test Suite for Noesis Source Intelligence Phase 3.
Verifies WorkingMemory evidence integration, LongTermMemory provenance,
ContextBuilder active source prompts, SourceSearchTool execution,
LLMBudgetManager source_enrichment category, and ResearchOrchestrator.
---------------------------------------------------------------------
"""

import pytest
from memory.working_memory import WorkingMemory
from memory.long_term import LongTermMemory
from memory.context_builder import ContextBuilder
from core.budget_manager import LLMBudgetManager
from tools.research_tools import SourceSearchTool
from sources.models import Evidence
from sources.status import SourceType
from sources.evidence import EvidencePack
from orchestrator.research_orchestrator import ResearchOrchestrator


def test_working_memory_source_evidence_integration():
    wm = WorkingMemory(verbose=False)
    assert wm.get_source_evidence_context() == ""

    ev = Evidence(
        chunk_id="chk_p3",
        source_id="src_pdf_9",
        text="Quantum entanglement principles described in active paper.",
        citation="[Quantum Paper, p. 5]",
        source_title="Quantum Paper",
        source_type=SourceType.PDF,
        page=5
    )
    pack = EvidencePack(query="quantum entanglement", active_source_ids=["src_pdf_9"], items=[ev])
    wm.set_evidence_pack(pack)

    ctx = wm.get_source_evidence_context()
    assert "ACTIVE SOURCE EVIDENCE" in ctx
    assert "[Quantum Paper, p. 5]" in ctx

    wm.clear()
    assert wm.evidence_pack is None


def test_long_term_memory_source_provenance():
    ltm = LongTermMemory(verbose=False)
    doc_id = ltm.store_research_finding(
        finding="Attentive transformers perform self-attention mechanisms over source tokens.",
        source_id="src_transformer_1",
        chunk_id="chk_tf_1",
        document_id="doc_tf_1",
        source_type="pdf"
    )
    assert doc_id is not None
    assert len(ltm._data["notes"]) > 0
    latest_note = ltm._data["notes"][-1]
    assert latest_note["source_id"] == "src_transformer_1"
    assert latest_note["chunk_id"] == "chk_tf_1"


def test_context_builder_source_evidence_prompt():
    cb = ContextBuilder()
    wm = WorkingMemory(verbose=False)

    ev = Evidence(
        chunk_id="chk_10",
        source_id="src_web_1",
        text="FastAPI backend SSE streaming handles live research phase updates.",
        citation="[Source: fastapi.tiangolo.com]",
        source_title="FastAPI Docs",
        source_type=SourceType.WEB
    )
    pack = EvidencePack(query="fastapi sse", active_source_ids=["src_web_1"], items=[ev])
    wm.set_evidence_pack(pack)

    messages = cb.build_prompt_messages(
        role_prompt="You are an AI research agent.",
        tools_prompt="",
        user_query="How does FastAPI handle SSE streaming?",
        working_memory=wm
    )

    assert len(messages) >= 1
    system_str = messages[0]["content"]
    assert "ACTIVE SOURCE EVIDENCE" in system_str
    assert "[Source: fastapi.tiangolo.com]" in system_str


def test_budget_manager_source_enrichment_category():
    bm = LLMBudgetManager(depth="standard")
    check = bm.check_preflight(category="source_enrichment")
    assert check["allowed"] is True

    bm.record_call(category="source_enrichment", input_tokens=100, output_tokens=50)
    assert bm.source_enrichment_calls == 1
    assert bm.get_summary()["source_enrichment_calls"] == 1


def test_source_search_tool_execution():
    tool = SourceSearchTool(active_source_ids=[])
    res = tool.run("test query")
    assert res.success is True
    assert "No matching evidence found" in res.output or "0" in res.output


def test_orchestrator_active_sources_backward_compatibility():
    # Test orchestrator instantiation with no active sources
    orc_no_src = ResearchOrchestrator(depth="quick", verbose=False)
    assert orc_no_src.active_source_ids == []

    # Test orchestrator instantiation with active sources
    orc_src = ResearchOrchestrator(depth="quick", active_source_ids=["src_1", "src_2"], verbose=False)
    assert orc_src.active_source_ids == ["src_1", "src_2"]
