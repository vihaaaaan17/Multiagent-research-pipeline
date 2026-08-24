"""
sources/evidence.py
---------------------------------------------------------------------
Evidence Layer & Citation Formatter for Noesis Source Intelligence.

Converts retrieved Chunk objects into normalized Evidence objects
and EvidencePacks with academic citations.
---------------------------------------------------------------------
"""

import urllib.parse
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from sources.models import Chunk, Evidence
from sources.status import SourceType
from sources.retrieval import SourceRetrievalEngine


def format_citation(ev: Evidence) -> str:
    """Format human-readable citation string from Evidence metadata."""
    title = ev.source_title or "Source"

    if ev.source_type == SourceType.PDF:
        page_str = f"p. {ev.page}" if ev.page and ev.page > 0 else ""
        sec_str = f"Sec. '{ev.section}'" if ev.section else ""
        details = ", ".join(filter(None, [sec_str, page_str]))
        return f"[{title}, {details}]" if details else f"[{title}]"

    elif ev.source_type == SourceType.WEB:
        domain = ""
        if ev.url:
            parsed = urllib.parse.urlparse(ev.url)
            domain = parsed.netloc
        label = domain or title
        return f"[Source: {label}]"

    elif ev.source_type in [SourceType.YOUTUBE, SourceType.AUDIO]:
        if ev.start_time is not None and ev.start_time >= 0:
            m1, s1 = int(ev.start_time // 60), int(ev.start_time % 60)
            if ev.end_time is not None and ev.end_time > ev.start_time:
                m2, s2 = int(ev.end_time // 60), int(ev.end_time % 60)
                return f"[{title}, {m1:02d}:{s1:02d}–{m2:02d}:{s2:02d}]"
            return f"[{title}, {m1:02d}:{s1:02d}]"
        return f"[{title}]"

    return f"[{title}]"


class EvidencePack(BaseModel):
    query: str
    active_source_ids: List[str] = Field(default_factory=list)
    items: List[Evidence] = Field(default_factory=list)
    total_tokens: int = 0


class EvidenceEngine:
    """
    Evidence layer managing hybrid vector + lexical search fusion
    and converting retrieved chunks into EvidencePacks.
    """

    def __init__(self, retrieval_engine: Optional[SourceRetrievalEngine] = None):
        self.retrieval_engine = retrieval_engine or SourceRetrievalEngine()

    def create_evidence_pack(
        self,
        query: str,
        active_source_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> EvidencePack:
        if active_source_ids is not None and len(active_source_ids) == 0:
            return EvidencePack(query=query, active_source_ids=[], items=[], total_tokens=0)

        chunks = self.retrieval_engine.search_vector(
            query=query,
            active_source_ids=active_source_ids,
            top_k=top_k
        )

        # If vector query returns no chunks (e.g. vague query like 'tell me what is this'),
        # fetch the primary chunks of active sources directly!
        if not chunks and active_source_ids:
            chunks = self.retrieval_engine.get_primary_chunks_for_sources(active_source_ids, max_chunks_per_source=3)

        evidence_items: List[Evidence] = []
        total_toks = 0

        for chk in chunks:
            title = chk.metadata.get("source_title", "Source")
            st_raw = chk.metadata.get("source_type", "text")

            try:
                st = SourceType(st_raw)
            except Exception:
                st = SourceType.TEXT

            ev = Evidence(
                chunk_id=chk.id,
                source_id=chk.source_id,
                text=chk.text,
                relevance_score=1.0,
                source_title=title,
                source_type=st,
                page=chk.page,
                section=chk.section,
                start_time=chk.start_time,
                end_time=chk.end_time,
                url=chk.metadata.get("url")
            )
            ev.citation = format_citation(ev)
            evidence_items.append(ev)
            total_toks += chk.token_count

        return EvidencePack(
            query=query,
            active_source_ids=active_source_ids or [],
            items=evidence_items,
            total_tokens=total_toks
        )
