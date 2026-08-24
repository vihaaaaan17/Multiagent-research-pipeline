"""
sources/retrieval.py
---------------------------------------------------------------------
Vector Projection & Retrieval Engine for Noesis Source Intelligence.

Leverages ChromaDB vector embeddings with metadata filtering
on active_source_ids, source_type, and source_id.
---------------------------------------------------------------------
"""

import os
import math
import re
from typing import List, Dict, Any, Optional
from sources.models import Chunk, Evidence
from sources.status import SourceType


class SourceRetrievalEngine:
    """
    Retrieval engine managing ChromaDB vector collection indexing
    and source-aware semantic search.
    """

    def __init__(self, chroma_dir: str = "chroma_db", collection_name: str = "noesis_sources"):
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._chunks_store: Dict[str, Chunk] = {}
        self._setup_chroma()

    def _setup_chroma(self) -> None:
        try:
            import chromadb
            os.makedirs(self.chroma_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.chroma_dir)
            self._collection = self._client.get_or_create_collection(name=self.collection_name)
        except Exception:
            self._client = None
            self._collection = None

    def index_chunks(self, chunks: List[Chunk], source_title: str = "", source_type: str = "text") -> None:
        if not chunks:
            return

        ids = []
        documents = []
        metadatas = []

        for chk in chunks:
            self._chunks_store[chk.id] = chk
            ids.append(chk.id)
            documents.append(chk.text)
            meta = {
                "source_id": chk.source_id,
                "document_id": getattr(chk, "document_id", chk.source_id),
                "source_type": str(source_type),
                "source_title": source_title or chk.metadata.get("source_title", ""),
                "page": int(chk.page) if chk.page is not None else -1,
                "section": chk.section or "",
                "start_time": float(chk.start_time) if chk.start_time is not None else -1.0,
                "end_time": float(chk.end_time) if chk.end_time is not None else -1.0,
                "token_count": int(chk.token_count)
            }
            metadatas.append(meta)

        if self._collection is not None:
            try:
                self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            except Exception:
                pass

    def delete_source_chunks(self, source_id: str) -> None:
        """Delete all indexed vector chunks for a specific source_id from ChromaDB and memory."""
        if not source_id:
            return
        to_del = [cid for cid, chk in self._chunks_store.items() if getattr(chk, "source_id", "") == source_id]
        for cid in to_del:
            self._chunks_store.pop(cid, None)

        if self._collection is not None:
            try:
                self._collection.delete(where={"source_id": source_id})
            except Exception as ex:
                print(f"[Retrieval Warning] Failed to delete chunks for source '{source_id}' from ChromaDB: {ex}")

    def search_vector(
        self,
        query: str,
        active_source_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Chunk]:
        """
        Vector search for query restricted to active_source_ids.
        Returns matching Chunk objects.
        """
        if active_source_ids is not None and len(active_source_ids) == 0:
            return []

        # ChromaDB query with metadata filter
        if self._collection is not None:
            try:
                where_filter = None
                if active_source_ids:
                    if len(active_source_ids) == 1:
                        where_filter = {"source_id": active_source_ids[0]}
                    else:
                        where_filter = {"$or": [{"source_id": sid} for sid in active_source_ids]}

                results = self._collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    where=where_filter
                )

                matched_chunks: List[Chunk] = []
                if results and "ids" in results and results["ids"]:
                    ret_ids = results["ids"][0]
                    ret_docs = results.get("documents", [[]])[0] if "documents" in results else []
                    ret_metas = results.get("metadatas", [[]])[0] if "metadatas" in results else []

                    for idx, cid in enumerate(ret_ids):
                        if idx < len(ret_docs) and idx < len(ret_metas):
                            doc_text = ret_docs[idx]
                            meta = ret_metas[idx] or {}
                            chk = Chunk(
                                id=cid,
                                source_id=meta.get("source_id", "unknown"),
                                document_id=meta.get("document_id") or meta.get("source_id") or "doc_unknown",
                                text=doc_text,
                                page=meta.get("page") if meta.get("page") != -1 else None,
                                section=meta.get("section") or None,
                                start_time=meta.get("start_time") if meta.get("start_time") != -1.0 else None,
                                end_time=meta.get("end_time") if meta.get("end_time") != -1.0 else None,
                                token_count=meta.get("token_count", len(doc_text.split())),
                                metadata=meta
                            )
                            matched_chunks.append(chk)

                if matched_chunks:
                    return matched_chunks
            except Exception:
                pass

        # Fallback lexical/keyword search if ChromaDB is unavailable or empty
        return self._search_lexical_fallback(query, active_source_ids, top_k)

    def get_primary_chunks_for_sources(self, active_source_ids: List[str], max_chunks_per_source: int = 3) -> List[Chunk]:
        """Retrieve initial/primary chunks directly from ChromaDB for active source IDs."""
        if not active_source_ids or self._collection is None:
            return []

        chunks: List[Chunk] = []
        try:
            for sid in active_source_ids:
                res = self._collection.get(
                    where={"source_id": sid},
                    limit=max_chunks_per_source
                )
                if res and "ids" in res and res["ids"]:
                    ids = res["ids"]
                    docs = res.get("documents", []) or []
                    metas = res.get("metadatas", []) or []
                    for idx, cid in enumerate(ids):
                        if idx < len(docs) and idx < len(metas):
                            doc_text = docs[idx]
                            meta = metas[idx] or {}
                            chk = Chunk(
                                id=cid,
                                source_id=meta.get("source_id", sid),
                                document_id=meta.get("document_id") or meta.get("source_id") or "doc_unknown",
                                text=doc_text,
                                page=meta.get("page") if meta.get("page") != -1 else None,
                                section=meta.get("section") or None,
                                start_time=meta.get("start_time") if meta.get("start_time") != -1.0 else None,
                                end_time=meta.get("end_time") if meta.get("end_time") != -1.0 else None,
                                token_count=meta.get("token_count", len(doc_text.split())),
                                metadata=meta
                            )
                            chunks.append(chk)
        except Exception:
            pass

        return chunks

    def _search_lexical_fallback(
        self,
        query: str,
        active_source_ids: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Chunk]:
        query_words = set(re.findall(r"\w+", query.lower()))
        if not query_words:
            return []

        scored_chunks = []
        for chk in self._chunks_store.values():
            if active_source_ids is not None and chk.source_id not in active_source_ids:
                continue

            chk_words = re.findall(r"\w+", chk.text.lower())
            overlap = sum(1 for w in query_words if w in chk_words)
            if overlap > 0:
                score = overlap / (math.log(len(chk_words) + 1) + 1.0)
                scored_chunks.append((score, chk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chk for _, chk in scored_chunks[:top_k]]

    def close(self) -> None:
        """Release underlying ChromaDB client connection."""
        self._collection = None
        self._client = None
