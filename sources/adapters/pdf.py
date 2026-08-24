"""
sources/adapters/pdf.py
---------------------------------------------------------------------
PDF Source Adapter for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from sources.adapters.base import SourceAdapter
from sources.models import Source, SourceDocument, SectionHeader
from sources.status import SourceType
from sources.extractors.pdf_extractor import extract_pdf_content
from sources.quality_gate import QualityGate


class PDFAdapter(SourceAdapter):
    """
    Adapter for PDF file sources.
    Extracts text per page, preserves page numbers & sections, and runs QualityGate.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.PDF

    def extract(self, source: Source) -> SourceDocument:
        file_path = source.origin
        extracted = extract_pdf_content(file_path)

        sections = [
            SectionHeader(title=s["title"], level=s.get("level", 1), page=s.get("page"))
            for s in extracted.get("sections", [])
        ]

        gate = QualityGate().evaluate(
            text=extracted["text"],
            num_pages=extracted.get("num_pages", 1),
            metadata=extracted.get("metadata")
        )

        return SourceDocument(
            source_id=source.id,
            title=source.title or "PDF Document",
            content=extracted["text"],
            sections=sections,
            metadata={**source.metadata, **extracted.get("metadata", {}), "num_pages": extracted.get("num_pages", 1)},
            provenance={"type": "pdf", "origin": file_path, "num_pages": extracted.get("num_pages", 1)},
            extraction_method=extracted.get("extraction_method", "pdf_extractor"),
            quality_gate=gate
        )
