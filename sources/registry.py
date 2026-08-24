"""
sources/registry.py
---------------------------------------------------------------------
Adapter Registry for Noesis Source Intelligence.
Maps SourceType enums to concrete SourceAdapter implementations.
---------------------------------------------------------------------
"""

from typing import Dict, Set
from sources.status import SourceType
from sources.adapters.base import SourceAdapter
from sources.adapters.text import TextAdapter
from sources.adapters.pdf import PDFAdapter
from sources.adapters.web import WebAdapter
from sources.adapters.youtube import YouTubeAdapter
from sources.adapters.audio import AudioAdapter


class SourceAdapterRegistry:
    """
    Registry for source type extraction adapters.
    """

    def __init__(self):
        self._adapters: Dict[SourceType, SourceAdapter] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(TextAdapter())
        self.register(PDFAdapter())
        self.register(WebAdapter())
        self.register(YouTubeAdapter())
        self.register(AudioAdapter())

    def register(self, adapter: SourceAdapter) -> None:
        self._adapters[adapter.source_type] = adapter

    def get_adapter(self, source_type: SourceType) -> SourceAdapter:
        if source_type not in self._adapters:
            raise KeyError(f"No SourceAdapter registered for source_type: '{source_type}'")
        return self._adapters[source_type]

    @property
    def supported_types(self) -> Set[str]:
        return {st.value for st in self._adapters.keys()}
