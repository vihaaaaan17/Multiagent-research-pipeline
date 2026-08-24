"""
sources/adapters/audio.py
---------------------------------------------------------------------
Audio Source Adapter for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from sources.adapters.base import SourceAdapter
from sources.models import Source, SourceDocument, SectionHeader
from sources.status import SourceType
from sources.extractors.audio_extractor import extract_audio_content
from sources.quality_gate import QualityGate


class AudioAdapter(SourceAdapter):
    """
    Adapter for local audio sources.
    Extracts timestamped transcripts and runs QualityGate.
    """

    @property
    def source_type(self) -> SourceType:
        return SourceType.AUDIO

    def extract(self, source: Source) -> SourceDocument:
        file_path = source.origin
        extracted = extract_audio_content(file_path)

        gate = QualityGate().evaluate(extracted["text"])

        return SourceDocument(
            source_id=source.id,
            title=source.title or extracted.get("title") or "Audio Source",
            content=extracted["text"],
            sections=[SectionHeader(title="Audio Transcript", level=1)],
            metadata={**source.metadata, "origin": file_path},
            provenance={"type": "audio", "origin": file_path},
            extraction_method=extracted.get("extraction_method", "audio_extractor"),
            quality_gate=gate
        )
