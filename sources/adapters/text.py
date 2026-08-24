"""
sources/adapters/text.py
---------------------------------------------------------------------
Raw Text Source Adapter for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

import re
from sources.adapters.base import SourceAdapter
from sources.models import Source, SourceDocument, SectionHeader
from sources.status import SourceType
from sources.quality_gate import QualityGate


class TextAdapter(SourceAdapter):
    """
    Adapter for raw text sources.
    Parses section headings (# Heading) and wraps text into SourceDocument.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.TEXT

    def extract(self, source: Source) -> SourceDocument:
        content = str(source.origin or source.metadata.get("content", "")).strip()

        sections = []
        headings = re.finditer(r"^(#{1,6})\s+(.+)$", content, re.MULTILINE)
        for m in headings:
            level = len(m.group(1))
            title = m.group(2).strip()
            sections.append(SectionHeader(
                title=title,
                level=level,
                start_char=m.start(),
                end_char=m.end()
            ))

        gate = QualityGate().evaluate(content)

        return SourceDocument(
            source_id=source.id,
            title=source.title or "Raw Text Source",
            content=content,
            sections=sections,
            metadata=source.metadata,
            provenance={"type": "text", "origin": "user_input"},
            extraction_method="text_direct",
            quality_gate=gate
        )
