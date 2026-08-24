# Noesis : Autonomous Multi-Agent Research & Source Intelligence System

An academic-grade Multi-Agent Research System built in Python, designed to perform end-to-end scientific research, deterministic source ingestion, symbolic mathematical derivations, numerical simulations, and long-form technical report generation.

The goal of Noesis is not to create another generic AI chatbot, but rather an autonomous, reproducible research engine focused purely on generating rigorous, evidence-backed academic outputs.

Powered strictly by Google Gemini (`gemini-3.1-flash-lite` primary model with instant zero-delay model failover cascade across Google Gemini endpoints), Source Intelligence Data Ingestion Pipeline, Two-Memory Architecture (GraphRAG Knowledge Graph + ChromaDB Vector Memory), Centralized Budget & Resilience Layer, and an 8-Phase ReAct Research Orchestrator.

---

## Overall System Architecture Diagram

```mermaid
flowchart TD
    User([User / Web Workstation UI]) --> API[FastAPI Backend Server\nbackend/api.py]
    
    subgraph Orchestration & Execution
        API -->|non-blocking SSE worker| Orc[Research Orchestrator\norchestrator/research_orchestrator.py]
        Orc -->|durable checkpoints| Chk[(Checkpoints Store\nreports/checkpoints/)]
        Orc --> BaseAgent[Base Agent & Specialists\nagents/base_agent.py & research_agents.py]
        BaseAgent --> ReAct[ReAct Reasoning Loop\ncore/react_loop.py]
        ReAct --> Tools[Research Tools Engine\ntools/research_tools.py]
    end

    subgraph Integrated Two-Memory & Source Subsystem
        BaseAgent <-->|query & evidence context| CB[Context Builder\nmemory/context_builder.py]
        CB <--> WM[Working Memory\nmemory/working_memory.py]
        CB <--> LTM[Long-Term Memory\nmemory/long_term.py]
        CB <--> SRet[Source Evidence Retriever\nsources/retrieval.py]
        
        WM -->|short-term turns| ST[Short-Term Sliding Window\nmemory/short_term.py]
        WM -->|hybrid extraction| KG[GraphRAG Knowledge Graph\nmemory/graph_memory.py]
        
        LTM -->|persistent facts| Facts[(Structured Facts Store)]
        LTM -->|vector search| VDB[(ChromaDB Vector Store)]
        
        SRet <-->|active source chunks| SStore[(Source Store & Vector Index\nsources/source_store.py)]
    end

    subgraph Generation & Evaluation Engine
        Orc -->|long-form document modes| GenEngine[Long-Form Generation Engine\ncore/report_generator.py]
        Orc -->|peer referee evaluation| Judge[Stateless Judge Agent\nagents/judge_agent.py]
    end

    subgraph Provider & Resilience Layer
        BaseAgent & GenEngine & Judge --> Router[Gemini Provider Router\ncore/providers.py]
        Router -->|primary| M1[gemini-3.1-flash-lite]
        M1 -->|429 rate limit / quota| M2[gemini-2.0-flash-lite]
        M2 -->|429 rate limit / quota| M3[gemini-1.5-flash]
        M3 -->|429 rate limit / quota| M4[gemini-2.5-flash]
        M4 -->|all exhausted| PauseState[PAUSED_RATE_LIMIT\nSave Checkpoint & Pause]
    end
```

---

## Source Intelligence & Data Ingestion Pipeline (`sources/`)

Noesis features an isolated, deterministic Source Intelligence Subsystem capable of ingesting multi-modal external reference documents and dynamically injecting verified citations and text evidence into agent reasoning steps and long-form report outputs.

### Detailed Data Ingestion Pipeline Architecture

```mermaid
flowchart TD
    subgraph Client Input Layer
        U1[PDF / Document File] --> RouteUpload[POST /api/sources/upload]
        U2[Web Article URL] --> RouteURL[POST /api/sources/url]
        U3[YouTube Video Link] --> RouteYT[POST /api/sources/youtube]
        U4[Audio File .mp3 .wav .m4a] --> RouteAud[POST /api/sources/audio]
        U5[Raw Text Snippet] --> RouteText[POST /api/sources/text]
    end

    subgraph Ingestion & Routing Layer
        RouteUpload & RouteURL & RouteYT & RouteAud & RouteText --> SService[Source Service\nsources/service.py]
        SService --> SRegistry[Source Registry\nsources/registry.py]
    end

    subgraph Specialized Extraction Engine
        SRegistry -->|pdf| PDFEx[PDF Extractor\nsources/extractors/pdf_extractor.py\npdfplumber + PyPDF2]
        SRegistry -->|web| WebEx[Web Extractor\nsources/extractors/web_extractor.py\nBeautifulSoup4 DOM Stripper]
        SRegistry -->|youtube| YTEx[YouTube Extractor\nsources/extractors/youtube_extractor.py\n3-Stage Fallback Engine]
        SRegistry -->|audio| AudEx[Audio Extractor\nsources/extractors/audio_extractor.py\nOpenAI Whisper Speech-to-Text]
        SRegistry -->|text| TextEx[Text Extractor\nsources/extractors/text_extractor.py\nDirect Snippet Importer]

        subgraph YouTube 3-Stage Fallback Engine
            YTEx -->|Stage 1| YT1[youtube-transcript-api]
            YT1 -->|fails| YT2[yt-dlp Subtitle Downloader]
            YT2 -->|fails| YT3[yt-dlp Audio Fetch + Whisper Transcription]
        end
    end

    subgraph Quality Gate & Verification
        PDFEx & WebEx & YT1 & YT2 & YT3 & AudEx & TextEx --> QGate[Source Quality Gate\nsources/quality_gate.py]
        QGate -->|Check 1| Q1[Character Count Threshold\nMinimum Word Length Check]
        QGate -->|Check 2| Q2[ASCII & Readability Ratio\nBinary Corruption Filter]
        QGate -->|Check 3| Q3[Text Normalization & UTF-8 Sanitization]
    end

    subgraph Chunking & Vector Indexing
        Q3 -->|validated raw document| Chunker[Semantic Chunker\nsources/chunker.py\n500 Tokens / 50 Overlap]
        Chunker -->|document metadata & chunks| SStore[Source Store\nsources/source_store.py]
        SStore -->|embedding generation| ChromaDS[(ChromaDB Vector Store\nCollection: mas_source_documents)]
        SStore -->|json metadata| MetaStore[(Source Metadata Registry\nsources/status.py)]
    end

    subgraph Retrieval & Agent Prompt Context Injection
        API2[FastAPI /api/sources/toggle] -->|active status toggle| MetaStore
        ReActLoop[Specialist Agent ReAct Step] -->|query| SRet[Source Evidence Retriever\nsources/retrieval.py]
        SRet -->|filter active_sources=True| ChromaDS
        ChromaDS -->|top-k semantic similarity chunks| CtxBuilder[Context Builder\nmemory/context_builder.py]
        CtxBuilder -->|formatted evidence citations| AgentPrompt["Specialist Agent Prompt\nSource Citation: paper.pdf (Chunk 2)"]
    end
```

### Specialized Extractor Modules (`sources/extractors/`)

1. PDF and Document Extractor (`pdf_extractor.py`):
   - Uses `pdfplumber` and `PyPDF2` to parse scientific papers and technical documents.
   - Extracts page-level pagination, section headings, and tabular data while preserving structural hierarchy.

2. Web Page Extractor (`web_extractor.py`):
   - Fetches target URLs using `requests` with custom user-agent headers.
   - Cleans HTML markup via `BeautifulSoup4`, stripping boilerplate navigation bars, scripts, advertisements, and footers to retain clean body prose.

3. YouTube Transcript Extractor (`youtube_extractor.py`):
   - Implements a resilient 3-stage fallback architecture:
     - Stage 1: Fetches official manual or auto-generated captions via `youtube-transcript-api`.
     - Stage 2: Downloads subtitle tracks via `yt-dlp` if transcript API fails.
     - Stage 3: Downloads video audio stream via `yt-dlp` and runs local OpenAI Whisper speech-to-text transcription for videos without captions.

4. Audio Extractor (`audio_extractor.py`):
   - Processes MP3, WAV, M4A, and AAC voice recordings, lecture audio, and podcast files.
   - Transcribes audio into timestamped text chunks using OpenAI Whisper.

5. Raw Text Extractor:
   - Direct importer for raw text snippets, research notes, and copy-pasted references.

### Source Quality Gate (`sources/quality_gate.py`)

Every extracted text payload must pass through the deterministic Quality Gate prior to vector indexing:
- Character Count Threshold: Rejects empty extractions or documents under the minimum text length limit.
- ASCII and Readability Ratio: Evaluates printable character density to filter out binary file corruptions or unreadable PDF font encodings.
- Content Integrity Sanitization: Normalizes whitespace, strips control codes, and formats clean UTF-8 strings.

---

## Google Gemini Engine & Model Failover Routing (`core/providers.py`)

Noesis operates exclusively on Google's Gemini models via the `GeminiProvider` class and `call_with_fallback()` router. To ensure zero downtime and uninterrupted long-form research execution, the system implements task-aware model routing and instant zero-delay failover cascades:

### Gemini API Model Router Architecture Diagram

```mermaid
flowchart TD
    Req([API Request Received]) --> Dec{"Determine Phase / Task Type"}

    %% Branch 1: Stage 1 Research
    Dec -->|"Stage 1 Research<br/>(Understand, Literature, Computation, Follow-ups)"| B1_Primary["Primary:<br/>GEMINI_RESEARCH_MODE<br/>(gemini-3.1-flash-lite)"]
    B1_Primary -->|200 OK| Out([Return Clean Output])
    B1_Primary -->|429 Rate Limit| B1_F1["Instant Failover (0ms)"]
    B1_F1 --> B1_M2["Try gemini-2.0-flash-lite"]
    B1_M2 -->|200 OK| Out
    B1_M2 -->|429 Rate Limit| B1_F2["Instant Failover (0ms)"]
    B1_F2 --> B1_M3["Try gemini-1.5-flash"]
    B1_M3 -->|200 OK| Out

    %% Branch 2: Deep Math & Evaluation
    Dec -->|"Deep Math & Evaluation<br/>(Mathematics, Judge)"| B2_Primary["Primary:<br/>GEMINI_PRO_MODEL<br/>(gemini-2.5-pro)"]
    B2_Primary -->|200 OK| Out
    B2_Primary -->|"429 Rate Limit / 50 RPD Limit"| B2_F1["Instant Failover (0ms)"]
    B2_F1 --> B2_M2["Try GEMINI_RESEARCH_MODE<br/>(gemini-3.1-flash-lite)"]
    B2_M2 -->|200 OK| Out

    %% Branch 3: Final Report Generation
    Dec -->|"Final Report Generation<br/>(Report Section Writer)"| B3_Primary["Primary:<br/>GEMINI_FINAL_MODEL<br/>(gemini-3.7-flash)"]
    B3_Primary -->|200 OK| Out
    B3_Primary -->|429 Rate Limit| B3_F1["Instant Failover (0ms)"]
    B3_F1 --> B3_M2["Try gemini-3.1-flash-lite"]
    B3_M2 -->|200 OK| Out
```

### 1. Task-Aware Model Routing
- Stage 1 Research (Understand, Literature, Computation, Follow-ups): Dispatches to `gemini-3.1-flash-lite` for high-throughput, rapid reasoning loops.
- Deep Mathematics & Evaluation (Mathematics, Peer Review Judge): Dispatches to `gemini-2.5-pro` for high-precision symbolic math derivations and referee critique.
- Final Report Generation (Report Section Writer): Dispatches to `gemini-3.7-flash` for long-form academic report synthesis.

### 2. Instant Failover Cascade Sequence (0ms Delay)
When any model hits an HTTP 429 rate limit, 50 RPD quota cap, or context window overflow, `GeminiProvider` immediately redirects execution to its designated fallback model with zero sleep delay.

### 3. Scientific Markdown & LaTeX Output Sanitization
Every LLM response is automatically processed through `sanitize_scientific_markdown()`:
- Normalizes Mathematical Alphanumeric Unicode Symbols (U+1D400 to U+1D7FF) to standard ASCII.
- Strips internal LLM reasoning/thinking preambles (e.g., `<think>...</think>`).
- Corrects non-standard LaTeX syntax errors (e.g., converting `\left\round` to `\text{round}\left(`).
- Cleans double-comma array artifacts and unclosed math block formatting.

---

## Memory Architecture (Working Memory + Long-Term Memory)

Noesis implements a decoupled Two-Memory Architecture coordinated by `ContextBuilder` (`memory/context_builder.py`):

### 1. Working Memory (`memory/working_memory.py`)
- Short-Term Context Window (`memory/short_term.py`): Maintains sliding conversation turn windows with token budgeting.
- Knowledge Graph Memory (`memory/graph_memory.py`): Powered by a NetworkX MultiDiGraph engine. 
  - Entity Schemas: Classifies nodes into `CONCEPT`, `EQUATION`, `METHOD`, `VARIABLE`, `METRIC`, `PERSON`, `ORGANIZATION`.
  - Alias Resolution: Maps synonymous terms (`2DEG`, `two-dimensional electron gas`) to canonical node IDs to prevent node duplication.
  - Hybrid Extraction: Always-on zero-cost regex extraction combined with selective, budget-bounded LLM extraction.
  - GraphRAG k-Hop Subgraph Retrieval: Retrieves 1-hop and 2-hop neighborhoods centered around the active research query and formats them directly into agent prompts.

### 2. Long-Term Memory (`memory/long_term.py`)
- Local ChromaDB Vector Store: Persists academic paper chunks, ingested user sources, and research notes locally with zero LLM embedding API cost.
- Structured Facts Store: Retains immutable facts and verified mathematical constants.

---

## Centralized Budget & API Resilience Architecture

To prevent API cost overrun, token rate limit spikes, and retry storms, Noesis enforces a centralized execution and budget control system:

### 1. Centralized LLM Budget Manager (`core/budget_manager.py`)
- Thread-safe budget tracking across every research run:
  - `max_llm_calls`, `calls_used`, `input_tokens_used`, `output_tokens_used`, `retry_calls`, `fallback_calls`, `kg_extraction_calls`, `react_calls`.
- Configurable Profiles & Hard Safety Ceiling:
  - `QUICK`: Max 15 LLM calls.
  - `STANDARD`: Max 30 LLM calls.
  - `DEEP`: Max 40 LLM calls.
  - `MAX_ABSOLUTE_LLM_CALLS = 45`: Absolute safety ceiling that can never be exceeded.
- Phase & Generation Protection: Reserves call/token allocations for report generation, synthesis, and judge evaluation so early ReAct loops cannot deplete the generation budget.

### 2. Bounded Execution Limits
- ReAct Turn Cap: Enforces `max_react_steps = 3` per tool-using turn (`core/react_loop.py`).
- KG LLM Extraction Cap: Caps LLM Knowledge Graph extractions at 4 calls per run (`memory/graph_memory.py`).

### 3. Memory Pollution Prevention Invariant
- Provider 429 rate limits, HTTP exceptions, transport errors, and timeout strings are strictly blocked from entering Working Memory, Knowledge Graph, or ChromaDB.

---

## The 8-Phase Research Pipeline

The `ResearchOrchestrator` (`orchestrator/research_orchestrator.py`) drives specialist agents through a structured, checkpointed workflow:

```text
[1. UNDERSTAND] ──► [2. LITERATURE] ──► [3. MATHEMATICS] ──► [4. COMPUTATION]
                                                                  │
[8. REPORT]     ◄── [7. SYNTHESIZE] ◄── [6. PEER REVIEW] ◄── [5. ENGINEERING]
```

- Phase 1 — UNDERSTAND: Research Planner decomposes prompt into 3-5 technical sub-problems.
- Phase 2 — LITERATURE: `LiteratureScout` queries arXiv, Wikipedia, and ingested source documents.
- Phase 3 — MATHEMATICS: `Mathematician` derives governing equations in LaTeX via `SymPyTool`.
- Phase 4 — COMPUTATION: `NumericalAnalyst` evaluates equations numerically via SciPy/NumPy.
- Phase 5 — ENGINEERING: `Engineer` validates physical bounds and dimensional units.
- Phase 6 — PEER REVIEW: `PeerReviewer` performs journal referee critique.
- Phase 7 — SYNTHESIZE: `Synthesizer` consolidates shared graph memory into a unified summary.
- Phase 8 — REPORT: `LongFormGenerator` produces final document in the requested mode.

---

## Workstation Web Interface & Memory Studio

Noesis includes a workstation web UI (`frontend/`) built with an Apple HIG-inspired dark aesthetic and zero-emoji typography:

- Memory Studio: Interactive 2D/3D Knowledge Graph visualizer powered by `vis-network` and `3d-force-graph`, allowing real-time exploration of research entities, equations, and relationships.
- Floating Draggable Source Context Rail: Attached documents box with butter-smooth drag physics, allowing users to move source chips anywhere across the viewport.
- Noesis Serif & Clean Typography: Custom `Instrument Serif` display typography paired with `Inter` body text.
- Strict Zero-Emoji Policy: Pure vector SVG icon set for clean technical presentation.

---

## Project Structure

```text
MAS/
├── backend/
│   └── api.py                   # FastAPI Backend (REST & SSE Real-Time Streaming)
├── frontend/
│   ├── index.html               # Workstation Web Interface
│   ├── styles.css               # Apple HIG Dark Theme & Noesis Typography
│   ├── app.js                   # SSE Event Router, Draggable Rail & Toggle State
│   └── assets/                  # High-Resolution Anti-Aliased Assets & Favicons
├── sources/                     # Source Intelligence Data Ingestion Subsystem
│   ├── service.py               # Source Service Router
│   ├── source_store.py          # Vector Storage & Metadata Management
│   ├── retrieval.py             # Active Source Evidence Retriever
│   ├── quality_gate.py          # Extraction Quality Gate & Text Sanitizer
│   ├── chunker.py               # Overlapping Text Chunker
│   ├── models.py                # Pydantic Document Models
│   └── extractors/              # Specialized Extractor Modules
│       ├── pdf_extractor.py     # PDF & Document Extractor
│       ├── web_extractor.py     # Web Article Extractor
│       ├── youtube_extractor.py # YouTube Transcript & Subtitle Extractor
│       └── audio_extractor.py   # Audio Whisper Speech-to-Text Extractor
├── core/
│   ├── budget_manager.py        # Centralized LLM Budget Manager
│   ├── providers.py             # Google Gemini Provider Layer & Fallback Router
│   ├── model_router.py          # Smart Model Complexity Router
│   ├── report_generator.py     # Generalized Long-Form Generation Engine
│   └── react_loop.py            # ReAct Reasoning Engine (Bounded Turns)
├── agents/
│   ├── base_agent.py            # Base Agent Class with Memory & Validation Gates
│   ├── research_agents.py       # Specialist Agent Factories
│   └── judge_agent.py           # Stateless Referee Judge Agent
├── memory/
│   ├── context_builder.py       # Dynamic Query & Source Context Constructor
│   ├── working_memory.py        # Unified Working Memory Wrapper
│   ├── graph_memory.py          # NetworkX Knowledge Graph Memory (GraphRAG)
│   ├── short_term.py            # Context Sliding Window
│   └── long_term.py             # ChromaDB Local Vector Store & Persistent Facts
├── tools/
│   ├── builtin_tools.py         # Calculator & Web Search
│   ├── research_skills.py       # Academic Skills Toolkit
│   └── research_tools.py        # SymPy, SciPy, Unit Converter, arXiv, Wikipedia
├── orchestrator/
│   └── research_orchestrator.py # 8-Phase Research Pipeline Controller
├── reports/                     # Markdown Output Reports & Checkpoints
├── config.py                    # Global Settings & Failover Utilities
├── research.py                  # Interactive Terminal CLI Application
└── requirements.txt             # Dependencies
```

---

## Getting Started

### 1. Installation
```bash
git clone https://github.com/vihaaaaan17/Noesis-Research-System.git
cd Noesis-Research-System
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the root workspace directory:
```env
GEMINI_API_KEY="your_google_gemini_api_key_here"
```

### 3. Running the Server & Workstation
Launch the FastAPI backend server:
```bash
python -m uvicorn backend.api:app --reload --port 8000
```
Open `http://localhost:8000` in your browser.

---

## License

Distributed under the MIT License.
