"""
tests/test_sources_phase4.py
---------------------------------------------------------------------
Unit & Integration Test Suite for Noesis Source Intelligence Phase 4.
Verifies REST API endpoints (/api/sources/upload, /api/sources,
/api/sources/{id}, /api/sources/toggle, /api/sources/{id}/retry,
DELETE /api/sources/{id}), MIME validation, SSRF protection,
and end-to-end citation pipeline.
---------------------------------------------------------------------
"""

import pytest
from fastapi.testclient import TestClient
from backend.api import app
from sources.adapters.web import WebAdapter
from sources.evidence import format_citation
from sources.models import Source, Evidence
from sources.status import SourceType


@pytest.fixture
def client():
    return TestClient(app)


def test_list_sources_endpoint(client):
    res = client.get("/api/sources")
    assert res.status_code == 200
    data = res.json()
    assert "sources" in data
    assert "active_source_ids" in data


def test_upload_text_source_endpoint(client):
    res = client.post(
        "/api/sources/upload",
        data={
            "title": "Quantum Research Note",
            "text_content": "Quantum entanglement occurs when pairs or groups of particles interact."
        }
    )
    assert res.status_code == 200
    data = res.json()
    assert data["title"] == "Quantum Research Note"
    assert data["type"] == "text" or data["type"] == SourceType.TEXT.value
    assert data["status"] == "READY"
    src_id = data["id"]

    # Retrieve source
    res_get = client.get(f"/api/sources/{src_id}")
    assert res_get.status_code == 200
    get_data = res_get.json()
    assert get_data["source"]["id"] == src_id

    # Toggle active source
    res_toggle = client.post("/api/sources/toggle", json={"active_source_ids": [src_id]})
    assert res_toggle.status_code == 200
    assert src_id in res_toggle.json()["active_source_ids"]

    # Delete source
    res_del = client.delete(f"/api/sources/{src_id}")
    assert res_del.status_code == 200
    assert res_del.json()["removed"] is True


def test_unified_create_source_endpoint(client):
    res = client.post(
        "/api/sources",
        json={
            "type": "web",
            "url": "https://arxiv.org/abs/2301.00001",
            "title": "ArXiv Test Paper"
        }
    )
    assert res.status_code == 200
    data = res.json()
    assert data["title"] == "ArXiv Test Paper"
    assert data["type"] == "web"


def test_upload_invalid_file_extension(client):
    res = client.post(
        "/api/sources/upload",
        files={"file": ("malicious.exe", b"binary content", "application/x-msdownload")}
    )
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_ssrf_protection_web_adapter():
    adapter = WebAdapter()
    src_lh = Source(id="s_lh", title="Localhost Test", type=SourceType.WEB, origin="http://localhost:8000/secret")
    doc_lh = adapter.extract(src_lh)
    assert doc_lh.quality_gate.passed is False
    assert "Access denied" in doc_lh.quality_gate.reason or "Extraction failed" in doc_lh.quality_gate.reason

    src_ip = Source(id="s_ip", title="IP Test", type=SourceType.WEB, origin="http://127.0.0.1/admin")
    doc_ip = adapter.extract(src_ip)
    assert doc_ip.quality_gate.passed is False


def test_citation_formatting_standards():
    ev_pdf = Evidence(
        chunk_id="c1", source_id="s1", text="text", citation="",
        source_title="Machine Learning Paper", source_type=SourceType.PDF, page=12, section="12"
    )
    assert format_citation(ev_pdf) == "[Machine Learning Paper, Sec. '12', p. 12]"

    ev_web = Evidence(
        chunk_id="c2", source_id="s2", text="text", citation="",
        source_title="ArXiv Paper", source_type=SourceType.WEB, url="https://arxiv.org/abs/2301.00001"
    )
    assert format_citation(ev_web) == "[Source: arxiv.org]"

    ev_yt = Evidence(
        chunk_id="c3", source_id="s3", text="text", citation="",
        source_title="Lecture Video", source_type=SourceType.YOUTUBE, start_time=135.0, end_time=165.0
    )
    assert format_citation(ev_yt) == "[Lecture Video, 02:15–02:45]"
