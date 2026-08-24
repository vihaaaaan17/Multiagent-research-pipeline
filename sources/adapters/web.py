"""
sources/adapters/web.py
---------------------------------------------------------------------
Web Page Source Adapter for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from sources.adapters.base import SourceAdapter
from sources.models import Source, SourceDocument, SectionHeader
from sources.status import SourceType
from sources.extractors.web_extractor import extract_web_content
from sources.quality_gate import QualityGate


class WebAdapter(SourceAdapter):
    """
    Adapter for Web URL sources.
    Fetches and cleans web content, preserves URL/headings, and runs QualityGate.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.WEB

    def extract(self, source: Source) -> SourceDocument:
        url = source.origin
        try:
            extracted = extract_web_content(url)
            sections = [
                SectionHeader(title=s["title"], level=s.get("level", 1))
                for s in extracted.get("sections", [])
            ]
            gate = QualityGate().evaluate(extracted["text"])
            return SourceDocument(
                source_id=source.id,
                title=source.title or extracted.get("title") or "Web Page Source",
                content=extracted["text"],
                sections=sections,
                metadata={**source.metadata, "url": url, "canonical_url": extracted.get("canonical_url")},
                provenance={"type": "web", "url": url, "canonical_url": extracted.get("canonical_url")},
                extraction_method=extracted.get("extraction_method", "web_bs4_cleaner"),
                quality_gate=gate
            )
        except Exception as ex:
            from sources.models import QualityGateResult
            return SourceDocument(
                source_id=source.id,
                title=source.title or url,
                content="",
                sections=[],
                metadata={**source.metadata, "url": url, "error": str(ex)},
                provenance={"type": "web", "url": url},
                extraction_method="web_failed",
                quality_gate=QualityGateResult(score=0.0, passed=False, reason=f"Extraction failed: {ex}")
            )
