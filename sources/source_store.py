"""
sources/source_store.py
---------------------------------------------------------------------
Persistence Store for Sources & Source Documents in Noesis.
Thread-safe JSON file store for Source canonical records and normalized SourceDocuments.
---------------------------------------------------------------------
"""

import os
import json
import threading
from typing import Dict, List, Optional
from sources.models import Source, SourceDocument
from sources.status import SourceStatus, SourceType


class SourceStore:
    """
    Thread-safe storage manager for Sources and extracted SourceDocuments.
    """

    def __init__(self, store_path: Optional[str] = None):
        if store_path is None:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            store_path = os.path.join(base_dir, "reports", "sources_store.json")

        self.store_path = store_path
        self._lock = threading.Lock()
        self._sources: Dict[str, Source] = {}
        self._documents: Dict[str, SourceDocument] = {}
        self._active_source_ids: List[str] = []

        self._ensure_store_file()
        self._load()

    def _ensure_store_file(self) -> None:
        os.makedirs(os.path.dirname(self.store_path), exist_ok=True)

    def _load(self) -> None:
        with self._lock:
            if not os.path.exists(self.store_path):
                return
            try:
                with open(self.store_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                self._active_source_ids = data.get("active_source_ids", [])
                for s_dict in data.get("sources", []):
                    try:
                        src = Source(**s_dict)
                        self._sources[src.id] = src
                    except Exception:
                        pass

                for d_dict in data.get("documents", []):
                    try:
                        doc = SourceDocument(**d_dict)
                        self._documents[doc.source_id] = doc
                    except Exception:
                        pass
            except Exception:
                pass

    def save(self) -> None:
        with self._lock:
            data = {
                "active_source_ids": self._active_source_ids,
                "sources": [s.model_dump() if hasattr(s, "model_dump") else s.dict() for s in self._sources.values()],
                "documents": [d.model_dump() if hasattr(d, "model_dump") else d.dict() for d in self._documents.values()]
            }
            with open(self.store_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

    def add_source(self, source: Source) -> None:
        with self._lock:
            self._sources[source.id] = source
            if source.id not in self._active_source_ids and source.status != SourceStatus.FAILED:
                self._active_source_ids.append(source.id)
        self.save()

    def get_source(self, source_id: str) -> Optional[Source]:
        with self._lock:
            return self._sources.get(source_id)

    def list_sources(self) -> List[Source]:
        with self._lock:
            return list(self._sources.values())

    def update_source_status(self, source_id: str, status: SourceStatus, error: Optional[str] = None) -> None:
        with self._lock:
            if source_id in self._sources:
                self._sources[source_id].status = status
                if error is not None:
                    self._sources[source_id].processing_error = error
        self.save()

    def add_document(self, doc: SourceDocument) -> None:
        with self._lock:
            self._documents[doc.source_id] = doc
        self.save()

    def get_document(self, source_id: str) -> Optional[SourceDocument]:
        with self._lock:
            return self._documents.get(source_id)

    def set_active_source_ids(self, source_ids: List[str]) -> None:
        with self._lock:
            self._active_source_ids = list(source_ids)
        self.save()

    def get_active_source_ids(self) -> List[str]:
        with self._lock:
            return list(self._active_source_ids)

    def remove_source(self, source_id: str) -> bool:
        with self._lock:
            removed = False
            if source_id in self._sources:
                del self._sources[source_id]
                removed = True
            if source_id in self._documents:
                del self._documents[source_id]
            if source_id in self._active_source_ids:
                self._active_source_ids.remove(source_id)
        if removed:
            self.save()
        return removed
