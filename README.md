---
title: ResearchLens
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.35.0"
app_file: streamlit_app.py
pinned: false
---

# 🔬 ResearchLens

A Streamlit and FastAPI research assistant that retrieves academic papers, extracts evidence from PDFs or abstracts, and produces cited reports with an evidence audit and explicit coverage gaps.

[Project history](HISTORY.md) · [Gemini setup and maintainer guidance](GEMINI.md)

---

## The Problem with LLMs in Academic Research

If you have ever asked ChatGPT, Claude, or any standard chatbot a research question like:
> *"Which paper introduced the Transformer architecture, and what was its BLEU score on WMT'14?"*

You've probably noticed that LLMs frequently:
- Cite papers that do not exist or invent non-existent DOIs.
- Attribute a technique to the wrong authors or the wrong year.
- Mix up numbers, benchmark results, and baseline models.
- Hallucinate citations (assigning `[1]` to a paper that was never mentioned).

ResearchLens searches scholarly databases, extracts source passages, and checks the citations and numeric context in the published report. Reports distinguish literal source quotations from semantically supported claims and label evidence drawn only from abstracts.

---

## How It Works: LangGraph State Machine with Adaptive Retry Loop

The default workflow uses **LangGraph** to separate research, evidence verification, and publication. Comparison requests have separate objectives and required evidence dimensions, such as mechanisms, benchmark results, and failure modes.

```text
preflight → plan_query → retrieve → rerank_fetch → verify_claims
  ↳ missing dimensions → retry_existing_evidence → coverage check
  ↳ gaps and retry budget → rewrite_query → retrieve
  ↳ ready or retries exhausted → write_report → final_audit
    ↳ repair needed → repair_report → final_audit
    ↳ publish_telemetry → save report and audit snapshot
```

### Why LangGraph Instead of a Plain Function Chain?
1. The graph can search the existing index for missing dimensions before it makes another round of provider requests.
2. `LANGGRAPH_MAX_RETRIES` and `MAX_REPAIRS` default to `2`. The graph also checks elapsed time and tracked provider requests before scheduling another provider retry through `RUN_BUDGET_SECONDS` and `RUN_MAX_PROVIDER_REQUESTS`.
3. The final audit checks each citation link, repairs or removes unsupported statements, and recalculates objective coverage from the published evidence. The saved audit snapshot drives the citation integrity shown in the report and UI.

### Job execution and publication

- FastAPI and Streamlit use the same job creation and workflow functions. With the same database URL, Streamlit history can reopen reports produced through FastAPI. The direct graph API runs the same research graph without creating a history record.
- Each background worker updates its job while it is running. Startup recovery and status reads mark jobs as interrupted after 30 minutes without an update. Cancellation and worker exceptions leave a terminal status and a failure reason.
- The paper inventory follows the most recent retrieval pass. Empirical reports require a successful final audit. The saved report carries the snapshot used by the export formats.
- Exact source sentences use direct text matching at the evidence stage. The verifier still checks relevance, attribution, and numerical consistency. NLI evaluates the remaining evidence pairs and synthesized claims.

Workers run inside the application process. Interrupted jobs must be submitted again. The supported persistence backends are SQLite and PostgreSQL.

---

## Key Features

- Search arXiv, Semantic Scholar, and OpenAlex. The report identifies failed or rate-limited sources and can use results from the providers that respond.
- Track each source quotation or supported claim to a reference and a PDF page or abstract. Bibliographies separate cited references from background reading.
- Compare methods with separate source selection per objective and show which evidence dimensions are supported, partial, or missing.
- Export reports from Streamlit as PDF, Markdown, HTML, or JSON. Optional LangSmith traces capture workflow stages and retry timing.
- Configure an OpenAI, Gemini, Qwen, Ollama, or local Hugging Face writer. [Gemini setup](GEMINI.md)

---

## Quick Start

### 1. Prerequisites
- Python 3.11 or newer installed.
- (Optional) NVIDIA GPU with CUDA if you want fast local embeddings and NLI. If no GPU is available, it automatically falls back to CPU.

### 2. Clone and Setup Environment

```bash
# Clone the repository
git clone https://github.com/keshav045/research-one-.git
cd research-one-

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Create your `.env` File
Create a `.env` file in the project root:

```ini
# LLM provider: openai | gemini | qwen | ollama | local
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-openai-api-key-here
OPENAI_MODEL=gpt-4o-mini

# Optional: Google Gemini (if using LLM_PROVIDER=gemini)
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.0-flash

# Optional: Academic API keys (improves rate limits)
SEMANTIC_SCHOLAR_API_KEY=
OPENALEX_API_KEY=
OPENALEX_EMAIL=your_email@domain.com

# Evidence models
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
NLI_MODEL=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
NLI_DEVICE=cuda
NLI_ENTAIL_THRESHOLD=0.80

# LangSmith Tracing & Observability
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=researchlens

# Storage & Servers
DATABASE_URL=sqlite:///./researchlens.db
PDF_CACHE_DIR=./pdf_cache
HOST=127.0.0.1
PORT=8000
```

Use `NLI_DEVICE=cpu` on a CPU-only machine. For Gemini in Streamlit, set `LLM_PROVIDER` and `GEMINI_API_KEY` in `.streamlit/secrets.toml` or export them before launch. [Gemini setup](GEMINI.md)

### 4. Run the Project

You can run both the FastAPI backend and the Streamlit frontend with a single command:

```bash
# Launch both backend (port 8000) and frontend (port 8501)
python run_local.py
```

Or on Windows, double-click:
```bat
run_local.bat
```

Once running, open your browser:
- **Streamlit Web App:** [http://localhost:8501](http://localhost:8501)
- **FastAPI Backend:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## Deploying to Streamlit Cloud

If you want to host ResearchLens for free on Streamlit Community Cloud:

1. Fork or push this repository to your GitHub account.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app pointing to `streamlit_app.py`.
3. In **App settings > Secrets**, paste your configuration (matches the `.env` format):

```toml
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "sk-proj-your-openai-api-key-here"
OPENAI_MODEL = "gpt-4o-mini"

# Optional academic keys
SEMANTIC_SCHOLAR_API_KEY = ""
OPENALEX_API_KEY = ""
OPENALEX_EMAIL = "your_email@domain.com"

# Models
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_DEVICE = "cpu"
SKIP_MODEL_WARMUP = "true"
MAX_PDF_WORKERS = "4"

# LangSmith Observability Tracing
LANGSMITH_TRACING = "true"
LANGSMITH_API_KEY = "your_langsmith_api_key"
LANGSMITH_PROJECT = "researchlens"
```

When the app needs writable temporary storage, it can use `/tmp/researchlens_st.db`. Data in temporary storage can disappear when the deployment restarts.

---

## Project Structure

```text
research-one/
├── streamlit_app.py              # Main Streamlit user interface
├── run_local.py                  # One-click script launching backend & UI
├── run_local.bat                 # Windows one-click batch launcher
├── requirements.txt              # All dependencies (FastAPI, PyTorch, PyMuPDF, etc.)
├── requirements-streamlit.txt    # Streamlit Cloud deployment package list
│
├── backend/
│   ├── main.py                   # FastAPI app entry point & lifespan events
│   ├── config.py                 # Pydantic Settings & environment variables
│   ├── security.py               # Pre-flight query validation & narrative filters
│   ├── models/
│   │   ├── database.py           # SQLAlchemy SQLite setup & cloud /tmp fallback
│   │   └── schemas.py            # Pydantic schemas (Paper, Citation, Report)
│   ├── routers/
│   │   └── research.py           # REST endpoints (/api/research/*)
│   ├── services/
│   │   ├── paper_search_manager.py # Orchestrates parallel retrieval across sources
│   │   ├── paper_retrieval.py      # arXiv, Semantic Scholar & OpenAlex API clients
│   │   ├── pdf_extractor.py        # PyMuPDF engine, magic bytes & watermark removal
│   │   ├── ranker.py               # Canonical deduplication & MS-MARCO reranking
│   │   ├── vector_store.py         # Paper-scoped embedding indices (BGE-small)
│   │   ├── research_graph.py       # Workflow routing, retries and publication
│   │   ├── evidence.py             # Verbatim sentence extraction & claim matching
│   │   ├── nli_verifier.py         # DeBERTa-v3 Natural Language Inference audit
│   │   ├── local_llm_service.py    # Report synthesis, citation badge verification
│   │   ├── report_validator.py    # Final citation, evidence and coverage audit
│   │   ├── pdf_report.py           # PDF export
│   │   └── query_planner.py        # Question intent classifier & sub-query builder
│   └── tests/                    # Pytest test suite
│
└── evaluation/
    ├── benchmark.py              # Ground-truth evaluation runner
    ├── harness.py                # Dataset loader and test lifecycle harness
    ├── metrics.py                # Recall@k, MRR, NDCG@10, and Citation Precision
    ├── run_suite.py              # 13-module master evaluation suite
    └── dataset.json              # Curated academic research benchmark questions
```

---

## Running Tests & Benchmarks

The regression suite covers objective routing, citation integrity, PDF extraction, numeric context, and evidence coverage.

```bash
python -m pip install pytest pytest-asyncio respx
python -m pytest -m "not live"

# Evaluate five queries with cached inputs and write a separate output file
python -m evaluation.benchmark --offline --max 5 --output benchmark-smoke.tmp
```

---

## Frequently Asked Questions (FAQ)

#### 1. What happens if Semantic Scholar hits a rate limit?
The report records the rate limit. ResearchLens can continue with evidence it has already collected and results from the other selected providers.

#### 2. Can I run this completely offline or locally?
Export `LLM_PROVIDER=local`, `LLM_FALLBACK_LOCAL=true`, `EMBEDDING_BACKEND=local`, and `NLI_DEVICE=cpu` before launch to run model inference locally. Interactive investigations still contact the selected academic providers. Use the benchmark's `--offline` option to evaluate cached inputs with local models.

#### 3. Why was my question rejected?
ResearchLens enforces research-focused queries between 10 and 500 characters. If you paste a random story or ask a generic question like *"write a poem"* or *"tell me a joke"*, the pre-flight guard will politely prompt you to ask an academic or scientific research question.

---

## 💼 LangGraph Engineering & Interview Talking Points

### Resume Bullet
> *Orchestrated the academic synthesis pipeline as a LangGraph state machine with conditional routing and an autonomous retrieval-retry loop triggered when NLI-verified empirical claims fall below threshold; improved evidence corroboration and prevented synthesis hallucinations across multi-hop research queries.*

### Interview Q&A
- **Why LangGraph instead of a plain linear chain?**
  A linear chain is brittle: if initial keyword searches miss relevant preprints, the entire pipeline fails with an "insufficient evidence" error. LangGraph enables stateful cycles and conditional edges, turning retrieval into an adaptive, self-correcting loop.
- **What is in the graph state, and what does each node return?**
  State is a typed `ResearchState` (`TypedDict`) containing serializable fields (`question`, `sub_queries`, `papers`, `passages`, `verified`, `rejected`, `retries`). Each node strictly returns only the keys it updates, avoiding data pollution or unintended state overwrites.
- **How do you prevent infinite retry loops?**
  `route_after_verify` checks the configured retry limit, elapsed time, and recorded provider requests. `route_after_audit` separately limits report repairs.
- **What happens if retries are exhausted without enough evidence?**
  The graph publishes available audited evidence with coverage warnings. A run with no supported claims is marked `insufficient_evidence`.
- **What would you improve next?**
  Adding checkpointing (e.g., `MemorySaver` or SQLite checkpointer) for resumable investigations, and an optional human-in-the-loop review node when a report triggers the limited-evidence warning.

---

## License

This project is open-source under the MIT License. Contributions, bug reports, and pull requests are welcome.
