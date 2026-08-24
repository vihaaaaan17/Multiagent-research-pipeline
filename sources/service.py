"""
sources/service.py
---------------------------------------------------------------------
Source Ingestion Service for Noesis Source Intelligence.
Coordinates Source creation, adapter extraction, quality gate check,
retries, and persistence into SourceStore.
---------------------------------------------------------------------
"""

import time
import hashlib
from typing import Optional, List, Dict, Any
from sources.models import Source, SourceDocument, QualityGateResult
from sources.status import SourceStatus, SourceType
from sources.registry import SourceAdapterRegistry
from sources.source_store import SourceStore
from sources.quality_gate import QualityGate


class SourceService:
    """
    Service layer for managing the lifecycle of sources in Noesis.
    """

    def __init__(self, store: Optional[SourceStore] = None, registry: Optional[SourceAdapterRegistry] = None):
        self.store = store or SourceStore()
        self.registry = registry or SourceAdapterRegistry()

    def create_source(
        self,
        title: str,
        source_type: SourceType,
        origin: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Source:
        content_hash = hashlib.sha256(f"{source_type}:{origin}".encode("utf-8")).hexdigest()[:16]
        src = Source(
            title=title,
            type=source_type,
            origin=origin,
            status=SourceStatus.CREATED,
            content_hash=content_hash,
            metadata=metadata or {}
        )
        self.store.add_source(src)
        return src

    def ingest_source(self, source_id: str) -> SourceDocument:
        src = self.store.get_source(source_id)
        if not src:
            raise KeyError(f"Source with id '{source_id}' not found in store.")

        self.store.update_source_status(source_id, SourceStatus.PROCESSING)

        try:
            adapter = self.registry.get_adapter(src.type)
            doc = adapter.extract(src)

            # Evaluate Quality Gate
            gate_res: QualityGateResult = doc.quality_gate or QualityGate().evaluate(doc.content)

            if not gate_res.passed:
                err_msg = f"Extraction failed Quality Gate check (score={gate_res.score:.2f}): {gate_res.reason}"
                self.store.update_source_status(source_id, SourceStatus.FAILED, error=err_msg)
                raise ValueError(err_msg)

            self.store.add_document(doc)
            self.store.update_source_status(source_id, SourceStatus.READY)
            return doc

        except Exception as ex:
            err_msg = str(ex)
            self.store.update_source_status(source_id, SourceStatus.FAILED, error=err_msg)
            raise RuntimeError(f"Source ingestion failed for '{source_id}': {err_msg}") from ex

    def retry_source(self, source_id: str) -> SourceDocument:
        """Retry processing for a failed or stuck source."""
        self.store.update_source_status(source_id, SourceStatus.CREATED, error=None)
        return self.ingest_source(source_id)

    def list_sources(self) -> List[Source]:
        return self.store.list_sources()

    def get_source(self, source_id: str) -> Optional[Source]:
        return self.store.get_source(source_id)

    def get_document(self, source_id: str) -> Optional[SourceDocument]:
        return self.store.get_document(source_id)

    def remove_source(self, source_id: str) -> bool:
        return self.store.remove_source(source_id)

    def set_active_sources(self, source_ids: List[str]) -> None:
        self.store.set_active_source_ids(source_ids)

    def get_active_sources(self) -> List[str]:
        return self.store.get_active_source_ids()
