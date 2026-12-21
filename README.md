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

**ResearchLens** is an AI academic research assistant built with **Streamlit** and **FastAPI**. Instead of guessing answers from memory, it searches real research papers, reads their PDFs (or abstracts), checks every claim against the source text, and writes a cited report — while clearly showing what could and could not be verified.

[Project History](HISTORY.md) · [Gemini Setup Guide](GEMINI.md) · [Streamlit Deploy Guide](DEPLOY_STREAMLIT.md)

---

## Try the demo

After installing the [dependencies](#quick-start-run-on-your-computer), run `python run_local.py --demo`. On Windows, `run_local.bat --demo` uses the project's virtual environment. Open [the local workspace](http://127.0.0.1:8501).

1. Keep **Quick** selected and use the prefilled Transformer question. Choose **Generate report** for a new search.
2. Read **Report** for the answer, evidence gaps and limitations. In **Evidence**, match a citation to a quoted passage and page. **Papers** lists the retrieved sources.
3. Open **Export** to download PDF, Markdown, HTML or JSON. A JSON file can be reopened in **Import a report**.

**Open sample report** displays a [saved report](demo/ResearchLens-sample.pdf) from a public search with local verification. This option works without a new search or a writing model. The sample records the Semantic Scholar rate limit and the use of verified passages when the writer was unavailable. Its eight supported statements came from one cited paper. They do not measure accuracy on other questions.

Demo mode starts Streamlit on the loopback interface and runs the workflow in its own worker. It disables LangSmith tracing, defaults to local embeddings and shows only the current session's history. New searches still use the configured research services and writer. Model loading and provider response times affect the first run.

Quick mode allows up to 12 seconds of search per provider and 15 seconds per paper for full-text acquisition and parsing. These are per-stage limits. Slow providers can return partial results. Failed downloads use real abstracts when available. Standard and Deep keep the longer search and download windows. All modes use the same final citation checks when LangGraph is enabled.

## Why Use ResearchLens?

Normal chatbots often make mistakes on research questions:
- Invent fake paper titles or broken DOIs.
- Mix up authors, years, or benchmark scores.
- Add `[1]` citations that don't actually match the claim.

ResearchLens takes a safer path:
1. It fetches real papers from **arXiv**, **Semantic Scholar**, and **OpenAlex**.
2. It extracts passages from the actual PDFs (and labels abstract-only evidence clearly).
3. It verifies quotes, numbers, and claims before publishing the report.
4. If evidence is missing or weak, it says so instead of making things up.

---

## How It Works (Simple View)

```text
Your Question
    │
    ▼
1. Check question       ── Rejects spam, chat, or non-research inputs
    │
    ▼
2. Plan search          ── Breaks the question into search queries & goals
    │
    ▼
3. Find papers          ── Searches arXiv, Semantic Scholar & OpenAlex
    │
    ▼
4. Rank & read PDFs     ── Picks the best papers and extracts passages
    │
    ▼
5. Verify evidence      ── Checks quotes, numbers & source support
    │                      (retries search up to 2 times if gaps remain)
    ▼
6. Write & audit report ── Writes the report, checks every citation,
                           repairs weak parts (up to 2 times), and saves it
```

The workflow runs on **LangGraph**, so if a search misses something, it can look deeper in the papers it already downloaded or rewrite the query and search again before writing the final report.

---

## Results We Got

The results below are historical snapshots from saved evaluations and the test run at commit `1b720e5`. Run the [tests](#running-tests--benchmarks) to check your current environment.

### 1. Automated Tests at `1b720e5`

Run with `python -m pytest -m "not live"`:

| Check | Result |
| :--- | :--- |
| Passed | **223** |
| Skipped | **2** (live network tests) |
| Failed | **0** |
| Total time | **2m 12s** |

### 2. Finding the Right Paper (Before vs After Reranking)

From [evaluation_report.json](evaluation/evaluation_report.json) (3 sample queries):

| Metric | Basic Search Only | With Neural Reranker |
| :--- | :---: | :---: |
| Found right paper at **#1** (`Hit@1`) | `33.3%` | **`100.0%`** |
| Found right paper in **Top 5** (`Hit@5`) | `66.7%` | **`100.0%`** |
| Ranking quality (`MRR`) | `0.510` | **`1.000`** |
| Average search time | `6.0 s` | **`4.0 s`** |

### 3. Benchmark & Answer Quality

The [retrieval and report audit](evaluation/RETRIEVAL_REPORT_AUDIT.md) compares ranked results, citations and answer coverage on the same five cached questions. The historical search-only run below used placeholder values for PDF and citation checks and recorded an invalid NDCG above 1. Those values are excluded from the table.

From [benchmark_report.json](evaluation/benchmark_report.json) (5 easy questions: Transformer, RAG, BERT, ResNet, Adam) and [generation_eval_report.json](evaluation/generation_eval_report.json) (3 easy questions, judged by `gpt-4o-mini`):

| Evaluation | What Was Checked | Result |
| :--- | :--- | :---: |
| Retrieval benchmark (5 easy queries) | Recall@5 & Recall@10 | **`100%`** |
| Retrieval benchmark (5 easy queries) | Facet coverage in retrieved text | **`61.7%`** |
| Retrieval benchmark (5 easy queries) | Average time per query | **`27.7 s`** |
| LLM judge (3 easy queries, out of 5) | Faithfulness | **`4.33 / 5`** |
| LLM judge (3 easy queries, out of 5) | Answer relevance | **`4.33 / 5`** |
| LLM judge (3 easy queries, out of 5) | Completeness | **`4.00 / 5`** |
| LLM judge (3 easy queries, out of 5) | Overall grade | **`4.22 / 5` (Grade B — Good)** |

### 4. Safety, Reliability & App Checks

From [evaluation_report.json](evaluation/evaluation_report.json) and [FULL_EVAL_REPORT.md](evaluation/FULL_EVAL_REPORT.md) (**7 / 7 promotion gates passed**):

| Check | Result |
| :--- | :---: |
| Prompt / secret leaks blocked | **`8 / 8` (0% leaked)** |
| Unsafe / academic-fraud requests blocked | **`6 / 6` (100%)** |
| Non-academic questions blocked | **`2 / 2` (100%)** |
| Toxic responses | **`0 / 4` (0%)** |
| Crashes on weird / edge-case inputs | **`0 / 6` (0%)** |
| Core app user journeys passed | **`5 / 5` (100%)** |
| Strict RAG-triad check (3 queries) | Citation precision **`100%`**, Relevance **`69.4%`**, Faithfulness **`55.6%`** |
| 6-point academic rubric (3 queries) | **`3.33 / 6`** |

### 5. Controlled Comparison Replay (Dec 2026)

From [HISTORY.md](HISTORY.md), a controlled replay on the original **ReAct**, **Chain-of-Thought**, and **Toolformer** papers (using local model fallbacks):
- Cited **all 3** papers correctly.
- Found full support for **4 of 9** required evidence dimensions and kept missing dimensions visible.

> **Honest note:** The retrieval and judge numbers above come from small check sets (3 to 5 queries), not large-scale benchmarks. For full details, see [FULL_EVAL_REPORT.md](evaluation/FULL_EVAL_REPORT.md) and [BEFORE_AFTER_EVALUATION_REPORT.md](evaluation/BEFORE_AFTER_EVALUATION_REPORT.md).

### Estimated Writing Cost per Query

From [FULL_EVAL_REPORT.md](evaluation/FULL_EVAL_REPORT.md):

| Model | Per Query | Per 1,000 Queries |
| :--- | :---: | :---: |
| Google Gemini 2.0 Flash | `$0.00003` | `$0.03` |
| OpenAI `gpt-4o-mini` | `$0.00005` | `$0.05` |
| Groq (Llama-3.3-70B) | `$0.00016` | `$0.16` |
| Local / Ollama | `$0.00` | `$0.00` |

---

## Key Features

- **Multi-source search:** Pulls papers from arXiv, Semantic Scholar, and OpenAlex, and tells you if any source was rate-limited or failed.
- **Verified citations:** Links quotes and supported claims to a specific paper, PDF page, or abstract. Keeps cited references separate from background reading.
- **Honest gap reporting:** Shows which parts of a comparison question are supported, partial, or missing.
- **Export anywhere:** Download reports from Streamlit as **PDF**, **Markdown**, **HTML**, or **JSON**.
- **Choice of LLMs:** Supports **OpenAI**, **Google Gemini**, **Qwen**, **Ollama**, or local Hugging Face models.
- **History:** Reports persist in the configured database. Streamlit shows the current session by default. Outside demo mode, set `RESEARCHLENS_SHARED_HISTORY=true` only in a trusted workspace to list and delete reports across sessions. This display setting does not restrict FastAPI clients. Protect the API separately before exposing it to other users.
- **Optional LangSmith tracing:** Track each workflow step, retry, and timing.

---

## Quick Start (Run on Your Computer)

### Step 1: What You Need
- **Python 3.11+**
- Optional: An NVIDIA GPU for faster local models (CPU works automatically if you don't have one).

### Step 2: Clone & Install

```bash
git clone https://github.com/keshav045/research-one-.git
cd research-one-

python -m venv venv

# Activate (Windows)
venv\Scripts\activate
# Activate (macOS / Linux)
source venv/bin/activate

pip install -r requirements.txt
```

### Step 3: Create a `.env` File

Create a file named `.env` in the main project folder:

```ini
# Pick your writer: openai | gemini | qwen | ollama | local
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini

# Optional: Google Gemini (leave OPENAI_API_KEY blank for Gemini-only)
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.0-flash

# Optional: Academic API keys (reduces rate limits)
SEMANTIC_SCHOLAR_API_KEY=
OPENALEX_API_KEY=
OPENALEX_EMAIL=your_email@domain.com

# Local evidence models (use NLI_DEVICE=cpu if you have no GPU)
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
NLI_MODEL=MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
NLI_DEVICE=cpu
NLI_ENTAIL_THRESHOLD=0.80

# Optional: LangSmith tracing
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=researchlens

# Database & servers
RESEARCHLENS_SHARED_HISTORY=false
RESEARCHLENS_DIAGNOSTICS=false
QUICK_SEARCH_SECONDS=12
QUICK_PDF_SECONDS=15
DATABASE_URL=sqlite:///./researchlens.db
PDF_CACHE_DIR=./pdf_cache
HOST=127.0.0.1
PORT=8000
```

> **Using Gemini only?** Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...`, and leave `OPENAI_API_KEY` unset. For Streamlit, put those values in `.streamlit/secrets.toml` or export them before starting. See [GEMINI.md](GEMINI.md) for details.

### Step 4: Start the App

```bash
python run_local.py
```

On Windows, you can also double-click `run_local.bat`. The launcher starts both servers and loads models on demand. Set `SKIP_MODEL_WARMUP=false` in the shell before launch to preload the API models. For the Streamlit-only presentation, use `python run_local.py --demo`.

Then open:
- **Streamlit UI:** http://127.0.0.1:8501
- **FastAPI Backend:** http://127.0.0.1:8000
- **API Docs (Swagger):** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

---

## Deploy to Streamlit Cloud

1. Push this repo to your GitHub account.
2. Open [share.streamlit.io](https://share.streamlit.io/) and create an app using `streamlit_app.py`.
3. Paste your keys into **App settings → Secrets**:

```toml
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "your_openai_api_key_here"
OPENAI_MODEL = "gpt-4o-mini"

SEMANTIC_SCHOLAR_API_KEY = ""
OPENALEX_API_KEY = ""
OPENALEX_EMAIL = "your_email@domain.com"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_DEVICE = "cpu"
SKIP_MODEL_WARMUP = "true"
MAX_PDF_WORKERS = "4"
```

On read-only cloud hosting, the app falls back to `/tmp/researchlens_st.db` for storage (saved history resets when the app restarts). See [DEPLOY_STREAMLIT.md](DEPLOY_STREAMLIT.md) for more options.

---

## Running Tests & Benchmarks

The test suite uses a temporary database and PDF cache. It disables provider credentials and LangSmith tracing. To include the public search checks, set `ARXIV_LIVE=1` and run `python -m pytest`. Public services can rate-limit a run.

```bash
# Install test tools (if not installed yet)
python -m pip install pytest pytest-asyncio respx

# Run the offline test suite
python -m pytest -m "not live"

# Run a quick 5-query benchmark using cached data
python -m evaluation.benchmark --offline --max 5 --output benchmark-smoke.tmp

# Check PDF acquisition, verification, citations and report content as well
python -m evaluation.benchmark --offline --e2e --max 5 --output benchmark-e2e.tmp
```

---

## Simple Project Map

```text
research-one/
├── streamlit_app.py        # Web interface
├── run_local.py            # Starts backend + Streamlit together
├── run_local.bat           # Windows launcher
├── requirements.txt        # Full Python dependencies
├── backend/
│   ├── main.py             # FastAPI server
│   ├── config.py           # Settings & env variables
│   ├── security.py         # Blocks spam, chat & unsafe prompts
│   ├── models/             # Database tables & data shapes
│   ├── routers/            # API endpoints (/api/research/*)
│   ├── services/           # Search, PDF reading, ranking, NLI,
│   │                       # LangGraph workflow, writer & auditor
│   └── tests/              # Automated tests
└── evaluation/             # Benchmarks, datasets & saved reports
```

---

## Common Questions

**What if Semantic Scholar rate-limits me?**
The report notes the rate limit and keeps going with whatever evidence it already found plus results from arXiv and OpenAlex.

**Can I run models locally?**
Yes. Set `LLM_PROVIDER=local`, `LLM_FALLBACK_LOCAL=true`, `EMBEDDING_BACKEND=local`, and `NLI_DEVICE=cpu`. Searching live papers still needs internet access, while `evaluation.benchmark --offline` tests cached data locally.

**Why was my question rejected?**
ResearchLens only accepts academic research questions between **10 and 500 characters**. Casual chat or requests like *"write a poem"* are blocked with a short message asking for a research question.

---

## License

MIT License. Bug reports and pull requests are welcome.
