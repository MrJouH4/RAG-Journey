# RAG Journey 🧠 → RAG Lab 🧪

From RAG basics to a production-style **RAG Lab**: one app where every advanced retrieval
technique is a switch you can flip, inspect stage by stage, compare side by side, and score
with RAGAS.

> **Why this exists:** most RAG demos hard-wire one pipeline. RAG Lab answers the question that
> matters in practice: *which techniques actually improve retrieval on **my** documents, and by how much?*

---

## 🧪 RAG Lab (`04_research_assistant/`)

| | |
|---|---|
| **🔬 Ask** | Build a pipeline from presets or individual switches, ask a question, get a cited answer plus a **full trace**: rewritten queries, dense vs BM25 rankings, RRF fusion, child→parent expansion, cross-encoder rank changes, per-stage latency. |
| **⚖️ Compare** | Run one question through two pipelines side by side: answers, sources, context overlap, latency, LLM calls. |
| **📊 Evaluate** | Generate a synthetic test set from your PDFs (or write your own), score several pipelines with **RAGAS** (faithfulness, answer relevancy, context precision, context recall), and keep a leaderboard of runs. |
| **🤖 Agentic mode** | LangGraph state machine: route → retrieve → grade chunks → rewrite query & retry → generate → groundedness check. |

### Architecture

```mermaid
flowchart LR
    Q([Question]) --> R{Agentic?}
    R -- router --> F
    subgraph Pipeline["Configurable retrieval pipeline"]
        F[🏷️ Self-query<br/>metadata filter] --> T[✍️ Query transform<br/>Multi-query / HyDE]
        T --> S[🔎 Search<br/>FAISS · BM25 · Hybrid RRF]
        S --> P[🧩 Child → parent<br/>expansion]
        P --> RR[🎯 Cross-encoder<br/>rerank]
    end
    RR --> G{Grade<br/>chunks}
    G -- none relevant --> W[Rewrite query] --> T
    G -- relevant --> A[💬 Cited answer<br/>Groq gpt-oss-20b]
    A --> H[Groundedness<br/>check]
    S -.-> TR[(Trace:<br/>every stage's<br/>inputs, outputs, ms)]
```

Every box is optional except search and generation. The trace records what each stage did, so
improvements are visible rather than assumed.

### Engineering notes

- **Indexes built once, cached in memory.** On upload, each PDF is chunked at two granularities (512-char chunks and 128-char children linked to their parents), embedded into FAISS, and indexed in BM25. Queries never re-read PDFs or rebuild indexes.
- **Own hybrid fusion.** RRF is implemented directly instead of using `EnsembleRetriever`, so the per-list ranks behind every fused score appear in the trace.
- **Rerank against the real question.** With HyDE or multi-query, the cross-encoder still scores chunks against the user's original question, not the generated text.
- **HyDE done properly.** The hypothetical document drives dense search only; BM25 keeps the user's exact keywords.
- **Self-query with guardrails.** LLM-extracted filters are validated against the actual indexed files, and a malformed reply falls back to unfiltered search.
- **Evaluation that proves something.** The same question set is run through each config and scored by RAGAS, with average latency and LLM calls, so quality is weighed against cost.

### Run it

```bash
cd 04_research_assistant
cp .env.example .env          # add your GROQ_API_KEY
docker compose up --build
```

- UI: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

Without Docker (dependencies are managed with [uv](https://docs.astral.sh/uv/) and pinned in `uv.lock`):

```bash
cd 04_research_assistant
uv sync                                            # creates .venv with backend + frontend groups
uv run uvicorn main:app --app-dir backend --port 8000
uv run streamlit run frontend/app.py               # in a second terminal
```

Each Docker image installs only its own dependency group (`uv sync --frozen --only-group backend|frontend`),
and on Linux, `torch` resolves to the CPU-only wheel index.

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/presets` | Named pipeline configs (Naive, Hybrid, HyDE, RAG-Fusion, Parent-Child, Self-Query, Agentic…) |
| `POST` | `/upload` | Index one or more PDFs |
| `GET` / `DELETE` | `/files`, `/files/{name}`, `/clear` | Manage the document set |
| `POST` | `/query` | `{question, config}` → answer, cited sources, stage trace, latency, LLM calls |
| `POST` | `/compare` | Run two configs on one question in parallel |
| `POST` | `/eval/testset` | LLM-generated question / ground-truth pairs from your documents |
| `POST` | `/evaluate` | RAGAS scores for each chosen config; saved to the leaderboard |
| `GET` | `/leaderboard` | Past evaluation runs |

---

## 📚 The learning path behind it

Each technique was first explored in isolation, then brought into RAG Lab as a pipeline stage.

```bash
RAG-Journey/
├── 01_basics/                       # loader, splitter, embeddings + FAISS, basic LCEL chain
├── 02_advanced/
│   ├── 01-reranking.ipynb           # → RAG Lab: 🎯 cross-encoder rerank
│   ├── 02-hybrid-search.ipynb       # → RAG Lab: 🔎 BM25 + FAISS + RRF
│   ├── 03-query-transformation.ipynb# → RAG Lab: ✍️ multi-query / HyDE
│   ├── 04-rag-evaluation.ipynb      # → RAG Lab: 📊 RAGAS leaderboard
│   ├── 05-parent-child.ipynb        # → RAG Lab: 🧩 child → parent retrieval
│   └── 06-metadata-filtering.ipynb  # → RAG Lab: 🏷️ self-query filter
├── 03_deployment/                   # first FastAPI + Docker deployment of a basic RAG API
└── 04_research_assistant/           # 🧪 RAG Lab (backend/ FastAPI + frontend/ Streamlit)
    ├── backend/rag/
    │   ├── config.py      # PipelineConfig + presets
    │   ├── store.py       # two-level FAISS + BM25 store, persisted and cached
    │   ├── stages.py      # filter, query transform, search + RRF, parent expansion, rerank
    │   ├── agent.py       # LangGraph agentic loop
    │   ├── pipeline.py    # assembles stages from a config
    │   ├── generator.py   # cited answer generation
    │   ├── evaluation.py  # synthetic test sets, RAGAS, leaderboard
    │   └── trace.py       # per-stage trace recording
    └── frontend/app.py
```

## Tech stack

- **Orchestration:** LangChain (LCEL), **LangGraph** (agentic loop)
- **API / UI:** FastAPI + Uvicorn, Streamlit
- **LLM:** Groq `openai/gpt-oss-20b` (configurable via `LLM_MODEL`)
- **Embeddings:** `all-MiniLM-L6-v2` · **Vector store:** FAISS · **Lexical:** BM25 (`rank-bm25`)
- **Reranker:** cross-encoder `ms-marco-MiniLM-L-6-v2`
- **Evaluation:** RAGAS
- **Packaging:** Docker Compose (CPU-only torch, models baked into the image, persistent volume)

## Roadmap

- [x] Loading, splitting, embeddings, FAISS, basic LCEL chain
- [x] Reranking · Hybrid search · Query transformation · RAGAS · Parent-child · Metadata filtering
- [x] FastAPI + Docker deployment
- [x] **RAG Lab:** configurable pipeline, stage traces, side-by-side compare, evaluation leaderboard
- [x] **Agentic RAG:** LangGraph router, relevance grading, query rewriting, groundedness check
- [ ] Streaming answers · conversation memory · more document types

---
Built by [MrJouH4](https://github.com/MrJouH4) | Learning in public 🚀
