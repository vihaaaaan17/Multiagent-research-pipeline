"""
sources/models.py
---------------------------------------------------------------------
Core Data Models for Noesis Source Intelligence.

Defines:
  - Source: Canonical user source record
  - SourceDocument: Normalized extraction result
  - Chunk: Searchable chunk unit
  - Evidence: Formatted evidence object for research agents
  - QualityGateResult: Deterministic extraction score & metrics
---------------------------------------------------------------------
"""

import time
import uuid
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from sources.status import SourceStatus, SourceType


class QualityGateResult(BaseModel):
    score: float = 1.0
    passed: bool = True
    reason: str = "Passed deterministic quality checks"
    metrics: Dict[str, Any] = Field(default_factory=dict)


class Source(BaseModel):
    id: str = Field(default_factory=lambda: f"src_{uuid.uuid4().hex[:10]}")
    title: str
    type: SourceType
    origin: str  # file path, URL, or video ID
    status: SourceStatus = SourceStatus.CREATED
    content_hash: Optional[str] = ""
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    processing_error: Optional[str] = None


class SectionHeader(BaseModel):
    title: str
    level: int = 1
    start_char: int = 0
    end_char: int = 0
    page: Optional[int] = None


class SourceDocument(BaseModel):
    source_id: str
    title: str
    content: str
    sections: List[SectionHeader] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    provenance: Dict[str, Any] = Field(default_factory=dict)
    extraction_method: str = "deterministic"
    quality_gate: Optional[QualityGateResult] = None


class Chunk(BaseModel):
    id: str = Field(default_factory=lambda: f"chk_{uuid.uuid4().hex[:10]}")
    source_id: str
    document_id: str
    text: str
    position: int = 0
    page: Optional[int] = None
    section: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    token_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    chunk_id: str
    source_id: str
    text: str
    relevance_score: float = 1.0
    citation: str = ""
    source_title: str = ""
    source_type: SourceType = SourceType.TEXT
    page: Optional[int] = None
    section: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    url: Optional[str] = None
