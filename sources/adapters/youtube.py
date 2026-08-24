"""
sources/adapters/youtube.py
---------------------------------------------------------------------
YouTube Video Source Adapter for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from sources.adapters.base import SourceAdapter
from sources.models import Source, SourceDocument, SectionHeader
from sources.status import SourceType
from sources.extractors.youtube_extractor import extract_youtube_content
from sources.quality_gate import QualityGate


class YouTubeAdapter(SourceAdapter):
    """
    Adapter for YouTube video sources.
    Extracts timestamped transcripts and runs QualityGate.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.YOUTUBE

    def extract(self, source: Source) -> SourceDocument:
        url_or_id = source.origin
        extracted = extract_youtube_content(url_or_id)

        gate = QualityGate().evaluate(extracted["text"])
        if extracted.get("extraction_method") == "fallback_mock_transcript" and not extracted.get("segments"):
            from sources.models import QualityGateResult
            gate = QualityGateResult(
                score=0.2,
                passed=False,
                reason="YouTube video unavailable or transcript disabled",
                metrics={"char_count": len(extracted["text"]), "segments": 0}
            )

        return SourceDocument(
            source_id=source.id,
            title=source.title or extracted.get("title") or f"YouTube [{extracted.get('video_id')}]",
            content=extracted["text"],
            sections=[SectionHeader(title="Transcript", level=1)],
            metadata={**source.metadata, "video_id": extracted.get("video_id"), "segments": len(extracted.get("segments", []))},
            provenance={"type": "youtube", "video_id": extracted.get("video_id"), "url": f"https://www.youtube.com/watch?v={extracted.get('video_id')}"},
            extraction_method=extracted.get("extraction_method", "youtube_transcript"),
            quality_gate=gate
        )
