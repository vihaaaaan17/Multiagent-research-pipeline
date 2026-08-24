"""
sources/adapters/base.py
---------------------------------------------------------------------
Abstract Base Class for Source Adapters in Noesis Source Intelligence.
---------------------------------------------------------------------
"""

from abc import ABC, abstractmethod
from sources.models import Source, SourceDocument
from sources.status import SourceType


class SourceAdapter(ABC):
    """
    Abstract Base Class for all source extraction adapters.
    """

    @property
    @abstractmethod
    def source_type(self) -> SourceType:
        """Return the SourceType handled by this adapter."""
        pass

    @abstractmethod
    def extract(self, source: Source) -> SourceDocument:
        """
        Execute deterministic local extraction from the source.
        Returns normalized SourceDocument.
        """
        pass
