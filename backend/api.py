"""
backend/api.py
---------------------------------------------------------------------
Production FastAPI Backend Server for MAS.

Thin transport layer providing SSE real-time streaming endpoints over
ResearchOrchestrator, Knowledge Graph inspection, secured report lookup,
and static frontend file serving.
---------------------------------------------------------------------
"""

import os
import sys
import json
import asyncio
import time
from typing import Optional, AsyncGenerator, Dict, Any, List
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
import core.providers
from memory.working_memory import WorkingMemory
from memory.long_term import LongTermMemory
from evals.telemetry import TelemetryLogger
from orchestrator import ResearchOrchestrator
from agents.research_agents import (
    literature_scout, mathematician, engineer,
    numerical_analyst, peer_reviewer, synthesizer, report_writer
)

app = FastAPI(
    title="MAS - Research Agent System API",
    description="Multi-Agent Research Pipeline powered by Google Gemini & Knowledge Graph Shared Memory",
    version="2.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    if request.url.path.endswith(".css") or request.url.path.endswith(".js") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/api/health")
def health_check():
    """Health check endpoint returning system status."""
    return {
        "status": "online",
        "system": "Research Agent System (MAS)",
        "default_model": config.DEFAULT_MODEL,
        "api_key_configured": bool(config.GEMINI_API_KEY),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }


REPORTS_DIR = os.path.abspath("reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


@app.get("/api/reports")
def list_reports():
    """List all generated report files."""
    if not os.path.exists(REPORTS_DIR):
        return {"reports": []}

    files = []
    for fname in os.listdir(REPORTS_DIR):
        if fname.endswith(".md"):
            fpath = os.path.join(REPORTS_DIR, fname)
            stat = os.stat(fpath)
            files.append({
                "filename": fname,
                "size_bytes": stat.st_size,
                "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))
            })
    files.sort(key=lambda x: x["modified"], reverse=True)
    return {"reports": files}


@app.get("/api/reports/{filename}")
def get_report(filename: str):
    """Retrieve content of a specific report file with strict path-traversal protection."""
    target_path = os.path.abspath(os.path.join(REPORTS_DIR, filename))
    if os.path.commonpath([target_path, REPORTS_DIR]) != REPORTS_DIR:
        raise HTTPException(status_code=400, detail="Invalid report filename path traversal detected")

    if not os.path.exists(target_path):
        raise HTTPException(status_code=404, detail="Report file not found")

    with open(target_path, "r", encoding="utf-8") as f:
        content = f.read()
    return {"filename": filename, "content": content}


from fastapi import File, UploadFile, Form
from sources.service import SourceService
from sources.status import SourceType, SourceStatus
from sources.retrieval import SourceRetrievalEngine
from sources.chunker import SourceChunker

source_service = SourceService()

# Module-level singleton: all upload + evidence queries share one ChromaDB connection
# and one in-memory _chunks_store so chunks indexed at upload are still visible at query time.
_retrieval_engine = SourceRetrievalEngine()
_source_chunker = SourceChunker()


class SourceToggleRequest(BaseModel):
    active_source_ids: List[str]


@app.get("/api/sources")
def list_sources_endpoint():
    """List all ingested sources and current active source IDs."""
    sources = source_service.list_sources()
    active_ids = source_service.get_active_sources()
    return {
        "sources": [s.model_dump() if hasattr(s, "model_dump") else s.dict() for s in sources],
        "active_source_ids": active_ids
    }


@app.get("/api/sources/{source_id}")
def get_source_endpoint(source_id: str):
    """Retrieve details and extracted document summary for a source."""
    src = source_service.get_source(source_id)
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")
    doc = source_service.get_document(source_id)
    return {
        "source": src.model_dump() if hasattr(src, "model_dump") else src.dict(),
        "document": (doc.model_dump() if hasattr(doc, "model_dump") else doc.dict()) if doc else None
    }


@app.post("/api/sources/upload")
async def upload_source_endpoint(
    file: Optional[UploadFile] = File(None),
    title: Optional[str] = Form(None),
    source_type: Optional[str] = Form(None),
    text_content: Optional[str] = Form(None),
    url: Optional[str] = Form(None)
):
    """
    Ingest user source (PDF, Web URL, YouTube, Audio, Text).
    Runs deterministic extraction & quality gate.
    """
    origin = ""
    st = SourceType.TEXT
    src_title = title or "Attached Source"

    if file:
        filename = file.filename or "upload.txt"
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [".pdf", ".txt", ".md", ".mp3", ".wav", ".m4a", ".aac"]:
            raise HTTPException(status_code=400, detail=f"Unsupported file format '{ext}'. Allowed: PDF, Text, MP3, WAV, M4A.")

        uploads_dir = os.path.abspath("reports/uploads")
        os.makedirs(uploads_dir, exist_ok=True)
        save_path = os.path.join(uploads_dir, f"{int(time.time())}_{filename}")

        contents = await file.read()
        with open(save_path, "wb") as f:
            f.write(contents)

        origin = save_path
        src_title = title or filename
        st = SourceType.PDF if ext == ".pdf" else (SourceType.AUDIO if ext in [".mp3", ".wav", ".m4a", ".aac"] else SourceType.TEXT)

    elif url:
        origin = url.strip()
        if "youtube.com" in origin or "youtu.be" in origin:
            st = SourceType.YOUTUBE
        else:
            st = SourceType.WEB
        src_title = title or origin

    elif text_content:
        origin = text_content
        st = SourceType.TEXT
        src_title = title or "Raw Text Note"
    else:
        raise HTTPException(status_code=400, detail="Must provide file, url, or text_content.")

    src = source_service.create_source(title=src_title, source_type=st, origin=origin)

    # Ingest document & index into the shared vector engine BEFORE activating the source.
    # This ensures only successfully extracted sources enter the active context.
    ingest_ok = False
    try:
        doc = source_service.ingest_source(src.id)
        chunks = _source_chunker.chunk_document(doc)
        _retrieval_engine.delete_source_chunks(src.id)
        _retrieval_engine.index_chunks(chunks, source_title=doc.title, source_type=st.value)
        ingest_ok = True
    except Exception as ex:
        print(f"[API Warning] Source ingestion/indexing error for '{src.id}': {ex}")

    # Only activate the source if ingestion succeeded
    if ingest_ok:
        active_ids = source_service.get_active_sources()
        if src.id not in active_ids:
            source_service.set_active_sources(active_ids + [src.id])

    updated_src = source_service.get_source(src.id)
    return updated_src.model_dump() if hasattr(updated_src, "model_dump") else updated_src.dict()


class UnifiedSourceCreatePayload(BaseModel):
    type: str
    url: Optional[str] = None
    title: Optional[str] = None
    text: Optional[str] = None
    file_path: Optional[str] = None


@app.post("/api/sources")
async def create_source_endpoint(payload: UnifiedSourceCreatePayload):
    """
    Unified source creation endpoint accepting JSON payloads.
    Supports type = pdf, file, web, youtube, audio, text.
    """
    st_raw = (payload.type or "text").lower()
    src_title = payload.title or payload.url or "Attached Source"
    origin = payload.url or payload.text or payload.file_path or ""

    if st_raw in ["pdf", "file"]:
        st = SourceType.PDF
    elif st_raw == "web":
        st = SourceType.WEB
    elif st_raw == "youtube":
        st = SourceType.YOUTUBE
    elif st_raw == "audio":
        st = SourceType.AUDIO
    elif st_raw == "text":
        st = SourceType.TEXT
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported source type '{payload.type}'")

    if not origin and st != SourceType.TEXT:
        raise HTTPException(status_code=400, detail="Must provide url, text, or file_path for source creation.")

    src = source_service.create_source(title=src_title, source_type=st, origin=origin)

    # Ingest document & index into the shared vector engine BEFORE activating the source.
    ingest_ok = False
    try:
        doc = source_service.ingest_source(src.id)
        chunks = _source_chunker.chunk_document(doc)
        _retrieval_engine.delete_source_chunks(src.id)
        _retrieval_engine.index_chunks(chunks, source_title=doc.title, source_type=st.value)
        ingest_ok = True
    except Exception as ex:
        print(f"[API Warning] Source ingestion/indexing error for '{src.id}': {ex}")

    if ingest_ok:
        active_ids = source_service.get_active_sources()
        if src.id not in active_ids:
            source_service.set_active_sources(active_ids + [src.id])

    updated_src = source_service.get_source(src.id)
    return updated_src.model_dump() if hasattr(updated_src, "model_dump") else updated_src.dict()


@app.post("/api/sources/toggle")
def toggle_active_sources_endpoint(req: SourceToggleRequest):
    """Toggle active source IDs for research context retrieval."""
    source_service.set_active_sources(req.active_source_ids)
    return {"active_source_ids": source_service.get_active_sources()}


@app.post("/api/sources/clear")
def clear_sources_endpoint():
    """Clear all active sources for new chat session."""
    source_service.set_active_sources([])
    return {"status": "cleared", "active_source_ids": []}


@app.post("/api/sources/{source_id}/retry")
def retry_source_endpoint(source_id: str):
    """Retry ingestion for a failed source."""
    try:
        doc = source_service.retry_source(source_id)
        return {"status": "READY", "source_id": source_id}
    except Exception as ex:
        raise HTTPException(status_code=500, detail=str(ex))


@app.delete("/api/sources/{source_id}")
def delete_source_endpoint(source_id: str):
    """Remove source from store and active set."""
    removed = source_service.remove_source(source_id)
    return {"removed": removed, "source_id": source_id}


import threading

_ACTIVE_STREAM_LOCK = asyncio.Lock()
_WM_LOCK = threading.Lock()
_active_working_memory: Optional[WorkingMemory] = None

def get_active_working_memory() -> Optional[WorkingMemory]:
    with _WM_LOCK:
        return _active_working_memory

def set_active_working_memory(wm: WorkingMemory) -> None:
    global _active_working_memory
    with _WM_LOCK:
        _active_working_memory = wm

active_working_memory = None


@app.get("/api/research/stream")
async def stream_research(
    question: str = Query(..., description="Research question or topic"),
    depth: str = Query("standard", description="Research depth: quick, standard, or deep"),
    mode: str = Query("explanation", description="Output format mode")
):
    """
    SSE Endpoint streaming live research phase transitions, ReAct tool executions,
    Knowledge Graph updates, active source context, and the final synthesis report.
    """
    async def event_generator():
        def send_event(event_type: str, data: Dict[str, Any]) -> str:
            return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

        active_srcs = source_service.get_active_sources()

        yield send_event("status", {
            "visibility": "system",
            "category": "PHASE_STATUS",
            "message": f"Initializing Research Orchestrator ({depth.upper()} mode, mode='{mode}', active_sources={len(active_srcs)})..."
        })

        working_mem = WorkingMemory(verbose=False)
        working_mem._retrieval_engine = _retrieval_engine  # share the upload-time chunk index
        set_active_working_memory(working_mem)
        long_mem = LongTermMemory(verbose=False)

        # Pre-load evidence pack into working memory using the shared retrieval engine
        # so the orchestrator phases can access PDF/YouTube content immediately.
        if active_srcs:
            try:
                from sources.evidence import EvidenceEngine
                ep = EvidenceEngine(retrieval_engine=_retrieval_engine).create_evidence_pack(
                    query=question, active_source_ids=active_srcs, top_k=6
                )
                working_mem.set_evidence_pack(ep)
            except Exception as _ep_err:
                print(f"[API Warning] Pre-load evidence pack error: {_ep_err}")

        try:
            orc = ResearchOrchestrator(
                working_memory=working_mem,
                long_term_memory=long_mem,
                active_source_ids=active_srcs,
                depth=depth,
                mode=mode,
                verbose=False
            )

            active_phases = orc.DEPTH_PHASES.get(depth, orc.DEPTH_PHASES["standard"])

            yield send_event("pipeline_start", {
                "visibility": "system",
                "category": "PHASE_STATUS",
                "question": question,
                "depth": depth,
                "mode": mode,
                "total_phases": len(active_phases),
                "active_phases": [orc.PHASES[p][0] for p in active_phases]
            })

            # Execute pipeline non-blockingly via run_in_executor
            loop = asyncio.get_event_loop()
            result_future = loop.run_in_executor(None, orc.run, question)

            # Stream thinking and status events while research runs
            while not result_future.done():
                completed = len(orc.completed_phases)
                if completed < len(active_phases):
                    current_p_num = active_phases[completed] if completed < len(active_phases) else active_phases[-1]
                    p_name, p_desc = orc.PHASES[current_p_num]
                    
                    yield send_event("thinking", {
                        "visibility": "internal",
                        "category": "PHASE_STATUS",
                        "phase_name": p_name,
                        "phase_num": current_p_num,
                        "total_phases": len(active_phases),
                        "message": f"Executing Phase {current_p_num}/{len(active_phases)} ({p_name}): {p_desc}..."
                    })

                    val_stats = working_mem.graph_memory.validate()
                    # Export active graph to disk live during stream
                    try:
                        kg_export = working_mem.graph_memory.to_dict()
                        with open(os.path.join(REPORTS_DIR, "research_kg.json"), "w", encoding="utf-8") as kgf:
                            json.dump(kg_export, kgf, indent=2)
                    except Exception:
                        pass

                    yield send_event("kg_update", {
                        "visibility": "internal",
                        "category": "MEMORY_ACTIVITY",
                        "phase": p_name,
                        "num_nodes": val_stats["num_nodes"],
                        "num_edges": val_stats["num_edges"]
                    })

                await asyncio.sleep(1.0)

            # Retrieve final result from future
            try:
                final_result = await result_future
            except Exception as ex:
                yield send_event("pipeline_error", {
                    "visibility": "system",
                    "category": "ERROR",
                    "error": str(ex)
                })
                return

            if orc.status == "PAUSED_RATE_LIMIT":
                yield send_event("pipeline_paused", {
                    "visibility": "system",
                    "category": "PROVIDER_ACTIVITY",
                    "status": "PAUSED_RATE_LIMIT",
                    "run_id": orc.run_id,
                    "message": "Research pipeline paused due to rate limits across all providers. Checkpoint saved."
                })
                return

            # Export active Knowledge Graph to disk for live visualizer
            try:
                kg_export = working_mem.graph_memory.to_dict()
                with open(os.path.join(REPORTS_DIR, "research_kg.json"), "w", encoding="utf-8") as kgf:
                    json.dump(kg_export, kgf, indent=2)
                working_mem.graph_memory.save_to_json("long_term_graph.json")
            except Exception:
                pass

            # Export full budget & LLM telemetry record to disk
            budget_metrics = orc.budget.get_summary()
            with open(os.path.join("reports", "telemetry_last_run.json"), "w", encoding="utf-8") as tf:
                json.dump(budget_metrics, tf, indent=2)

            yield send_event("research_complete", {
                "visibility": "user",
                "category": "FINAL_RESPONSE",
                "run_id": orc.run_id,
                "status": orc.status,
                "report_markdown": final_result,
                "telemetry": budget_metrics
            })
        except Exception as err:
            yield send_event("pipeline_error", {
                "visibility": "system",
                "category": "ERROR",
                "error": f"Orchestrator error: {str(err)}"
            })

    return StreamingResponse(event_generator(), media_type="text/event-stream")


class FollowupRequest(BaseModel):
    question: str
    report_context: Optional[str] = ""
    history: Optional[list] = []


@app.post("/api/chat/followup")
def chat_followup(req: FollowupRequest):
    """Interactive follow-up question endpoint using query-aware memory retrieval and active source evidence."""
    wm = get_active_working_memory() or WorkingMemory(verbose=False)

    # Ingest active sources into working memory for follow-up query using the shared retrieval engine
    active_sids = source_service.get_active_sources()
    if active_sids:
        try:
            from sources.evidence import EvidenceEngine
            ep = EvidenceEngine(retrieval_engine=_retrieval_engine).create_evidence_pack(
                query=req.question, active_source_ids=active_sids, top_k=5
            )
            wm.set_evidence_pack(ep)
        except Exception as ex:
            print(f"[Followup Warning] Source evidence pack creation error: {ex}")

    query_context = wm.get_context(req.question)

    report_context_str = f"### PREVIOUS REPORT / CONVERSATION CONTEXT:\n{req.report_context}\n" if req.report_context else ""

    messages = [
        {
            "role": "system",
            "content": (
                "You are an academic AI research assistant. Answer the follow-up query with clean markdown and LaTeX for equations.\n"
                "CRITICAL CONSTRAINTS:\n"
                "1. DO NOT output any emojis (e.g. 🔹, 🧠, 📌, ✅, ⚠️, 📝, etc.).\n"
                "2. DO NOT output internal thinking processes, scratchpads, or 'Here's a thinking process:' preambles. Output ONLY the clean final answer.\n"
                "3. Use standard LaTeX math delimiters ($ ... $ for inline math, $$ ... $$ for display math).\n"
                "4. If active source evidence is provided below, directly base your answer on that evidence and reference the source title/citation.\n\n"
                f"{report_context_str}"
                f"### RELEVANT MEMORY & SOURCE EVIDENCE CONTEXT:\n{query_context}"
            )
        }
    ]

    if req.history:
        for item in req.history:
            messages.append({"role": item.get("role", "user"), "content": item.get("content", "")})

    messages.append({"role": "user", "content": req.question})

    raw_answer = config.call_with_fallback(
        messages=messages,
        primary_model=config.GEMINI_FINAL_MODEL,
        temperature=0.4,
        max_tokens=2500
    )
    answer = core.providers.sanitize_scientific_markdown(raw_answer)
    return {"answer": answer}


@app.get("/api/graph")
def get_knowledge_graph():
    """Return complete Knowledge Graph nodes and edges for live visualizer."""
    wm = get_active_working_memory()
    data = {}

    if wm:
        try:
            data = wm.graph_memory.to_dict()
        except Exception:
            pass

    if not data or not (data.get("nodes") or data.get("edges")):
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        paths_to_check = [
            os.path.join(root_dir, "reports", "research_kg.json"),
            os.path.join(root_dir, "long_term_graph.json")
        ]

        for p in paths_to_check:
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        content = json.load(f)
                        if content and (content.get("nodes") or content.get("edges")):
                            data = content
                            break
                except Exception:
                    pass

    if not data:
        wm = WorkingMemory(verbose=False)
        data = wm.graph_memory.to_dict()

    nodes_raw = data.get("nodes", [])
    edges_raw = data.get("edges", []) or data.get("links", [])

    nodes = []
    node_set = set()
    for n in nodes_raw:
        nid = str(n.get("name") or n.get("id") or "")
        if nid and nid not in node_set:
            node_set.add(nid)
            nodes.append({
                "id": nid,
                "label": nid,
                "type": str(n.get("entity_type") or n.get("type") or "CONCEPT").upper(),
                "description": n.get("description", ""),
                "facts": n.get("key_facts") or n.get("facts") or []
            })

    edges = []
    for e in edges_raw:
        s = str(e.get("source") or "")
        t = str(e.get("target") or "")
        if s and t:
            edges.append({
                "source": s,
                "target": t,
                "label": str(e.get("predicate") or e.get("relation") or "relates_to")
            })

    return {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "nodes": nodes,
        "edges": edges
    }


# Mount static frontend directory
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

@app.get("/favicon.ico")
def serve_favicon():
    fav_path = os.path.join(frontend_dir, "favicon.ico")
    if os.path.exists(fav_path):
        return FileResponse(fav_path, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="Favicon not found")

@app.get("/favicon.png")
def serve_favicon_png():
    fav_path = os.path.join(frontend_dir, "favicon.png")
    if os.path.exists(fav_path):
        return FileResponse(fav_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon PNG not found")

@app.get("/research/{full_path:path}")
def serve_research_spa(full_path: str):
    """Fallback route for SPA frontend navigation on /research/* routes."""
    index_file = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Index file not found")

if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
