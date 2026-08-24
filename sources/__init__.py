"""
sources/__init__.py
---------------------------------------------------------------------
Noesis Source Intelligence Module.
---------------------------------------------------------------------
"""

from sources.status import SourceStatus, SourceType
from sources.models import Source, SourceDocument, Chunk, Evidence, QualityGateResult
from sources.service import SourceService
from sources.chunker import SourceChunker
from sources.retrieval import SourceRetrievalEngine
from sources.evidence import EvidenceEngine, EvidencePack, format_citation

__all__ = [
    "SourceStatus",
    "SourceType",
    "Source",
    "SourceDocument",
    "Chunk",
    "Evidence",
    "QualityGateResult",
    "SourceService",
    "SourceChunker",
    "SourceRetrievalEngine",
    "EvidenceEngine",
    "EvidencePack",
    "format_citation",
]
