"""
sources/chunker.py
---------------------------------------------------------------------
Provenance-Aware Source Chunker for Noesis Source Intelligence.

Splits normalized SourceDocuments into searchable Chunk objects,
preserving page numbers, section headers, timestamps, and position tokens.
---------------------------------------------------------------------
"""

import re
import uuid
from typing import List, Optional
from sources.models import SourceDocument, Chunk


class SourceChunker:
    """
    Provenance-aware text chunker.
    Splits SourceDocument content into bounded overlapping chunks
    retaining document metadata, page numbers, sections, and timestamps.
    """

    def __init__(self, target_chunk_size: int = 1200, overlap: int = 200):
        self.target_chunk_size = target_chunk_size
        self.overlap = overlap

    def chunk_document(self, doc: SourceDocument) -> List[Chunk]:
        if not doc or not doc.content:
            return []

        text = doc.content
        chunks: List[Chunk] = []

        # Detect page markers --- [Page N] ---
        page_splits = list(re.finditer(r"---\s*\[Page\s+(\d+)\]\s*---", text, re.IGNORECASE))

        current_page: Optional[int] = None
        current_section: Optional[str] = None
        current_start_time: Optional[float] = None
        current_end_time: Optional[float] = None

        # Split text into paragraphs
        paragraphs = text.split("\n\n")
        current_buffer: List[str] = []
        current_length = 0
        position = 0

        for para in paragraphs:
            para_str = para.strip()
            if not para_str:
                continue

            # Check for page indicator
            page_match = re.search(r"---\s*\[Page\s+(\d+)\]\s*---", para_str, re.IGNORECASE)
            if page_match:
                current_page = int(page_match.group(1))

            # Check for section title indicator
            for sec in doc.sections:
                if sec.title and sec.title.lower() in para_str.lower():
                    current_section = sec.title

            # Check for timestamp indicator [MM:SS] or [HH:MM:SS]
            ts_matches = re.findall(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]", para_str)
            if ts_matches:
                first_ts = ts_matches[0]
                if len(first_ts) == 3 and first_ts[2]:
                    secs = int(first_ts[0]) * 3600 + int(first_ts[1]) * 60 + int(first_ts[2])
                else:
                    secs = int(first_ts[0]) * 60 + int(first_ts[1])

                if current_start_time is None:
                    current_start_time = float(secs)
                current_end_time = float(secs)

            current_buffer.append(para_str)
            current_length += len(para_str)

            if current_length >= self.target_chunk_size:
                chunk_text = "\n\n".join(current_buffer)
                token_count = max(1, len(chunk_text) // 4)

                chunks.append(Chunk(
                    id=f"chk_{uuid.uuid4().hex[:10]}",
                    source_id=doc.source_id,
                    document_id=doc.source_id,
                    text=chunk_text,
                    position=position,
                    page=current_page,
                    section=current_section,
                    start_time=current_start_time,
                    end_time=current_end_time,
                    token_count=token_count,
                    metadata={"source_title": doc.title, "extraction_method": doc.extraction_method}
                ))

                position += 1
                # Slide window overlap
                overlap_text = chunk_text[-self.overlap:] if len(chunk_text) > self.overlap else ""
                current_buffer = [overlap_text] if overlap_text else []
                current_length = len(overlap_text)
                current_start_time = None
                current_end_time = None

        # Flush remaining buffer
        if current_buffer and "".join(current_buffer).strip():
            chunk_text = "\n\n".join(current_buffer).strip()
            if len(chunk_text) > 10:
                token_count = max(1, len(chunk_text) // 4)
                chunks.append(Chunk(
                    id=f"chk_{uuid.uuid4().hex[:10]}",
                    source_id=doc.source_id,
                    document_id=doc.source_id,
                    text=chunk_text,
                    position=position,
                    page=current_page,
                    section=current_section,
                    start_time=current_start_time,
                    end_time=current_end_time,
                    token_count=token_count,
                    metadata={"source_title": doc.title, "extraction_method": doc.extraction_method}
                ))

        return chunks
