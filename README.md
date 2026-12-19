<div align="center">

# METIS

**Enterprise knowledge intelligence: grounded answers from your own documents, with a source for every claim.**

[![CI](https://github.com/dahiya-lakshay/metis/actions/workflows/ci.yml/badge.svg)](https://github.com/dahiya-lakshay/metis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-black.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-black.svg)
![React 18](https://img.shields.io/badge/React-18-black.svg)

</div>

![METIS assistant answering from indexed documents, with every statement cited to one of two sources](docs/screenshots/assistant.png)

## Why

Keyword search returns files, not answers. A general-purpose LLM returns answers, but it can't
say where they came from, and it will invent one when the facts are missing. METIS is a
retrieval-augmented generation (RAG) system built around **verifiability**:

- every answer is generated **only** from passages retrieved from your own documents;
- every claim carries an inline `[n]` marker that links to the exact chunk, page and file;
- when the documents don't contain the answer, METIS **says so** instead of guessing;
- every request is traced and every answer is scored, so retrieval quality can be measured
  rather than assumed.

## Highlights

| | |
|---|---|
| **Hybrid retrieval** | Dense vectors (ChromaDB) + BM25, fused with Reciprocal Rank Fusion, then reranked by a cross-encoder |
| **Grounded streaming** | Server-Sent Events: citations arrive first, then tokens; `[n]` markers always match their source cards |
| **Runs at $0** | OpenAI, Groq's free tier or a local Ollama model behind one OpenAI-compatible client, with a deterministic demo mode when none is configured |
| **Guardrails** | Prompt-injection and harmful-request blocking, output validation, PII detection and masking |
| **Evaluation** | Faithfulness, answer relevancy and context precision scored for every answer |
| **Observability** | Per-request traces with retrieval/generation latency, analytics charts, component health |
| **Engineering** | 44 hermetic tests, ruff + ESLint + strict TypeScript, CI with a Docker build gate |

## Architecture

```mermaid
flowchart TB
    subgraph ING["1 · Ingestion (background task)"]
        direction LR
        U["Upload<br/>PDF · DOCX · TXT · MD"] --> X["Extract text<br/>page-aware"] --> C["Chunk<br/>overlapping windows"] --> E["Embed<br/>all-MiniLM-L6-v2"]
    end
    subgraph STORE["2 · Storage"]
        direction LR
        V[("ChromaDB<br/>chunk vectors, cosine HNSW")] ~~~ M[("SQLite<br/>documents · chats · traces · scores")]
    end
    subgraph RET["3 · Hybrid retrieval"]
        direction LR
        Q["Question"] --> G{"Input<br/>guardrails"} --> D["Dense<br/>top-20"] --> B["BM25<br/>rescoring"] --> R["Reciprocal<br/>Rank Fusion"] --> CE["Cross-encoder<br/>top-5"]
    end
    subgraph GEN["4 · Grounded generation"]
        direction LR
        P["Prompt with<br/>numbered sources"] --> L["LLM<br/>OpenAI · Groq · Ollama"] --> S["SSE stream<br/>citations → tokens → done"] --> T["Trace +<br/>evaluation"]
    end
    ING --> STORE --> RET --> GEN
```

**Request lifecycle** for `POST /api/v1/chat/stream`:

```mermaid
sequenceDiagram
    participant UI as React UI
    participant API as FastAPI
    participant RET as Retrieval
    participant LLM as LLM provider
    participant DB as SQLite

    UI->>API: question, conversation_id, top_k
    API->>API: input guardrails (reject with 400 + reason)
    API->>RET: hybrid retrieve
    RET-->>API: top-k chunks with 0–1 relevance
    API-->>UI: event: citations
    API->>LLM: grounded prompt + last 6 turns
    loop streaming
        LLM-->>API: token
        API-->>UI: event: token
    end
    API-->>UI: event: done (latency, provider)
    API-)DB: background: messages, trace, evaluation scores
```

The design of each stage, the data model and the full API are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/overview.png" alt="Overview dashboard"><br><sub><b>Overview</b>: corpus size, query volume, latency and live pipeline health.</sub></td>
    <td width="50%"><img src="docs/screenshots/repository.png" alt="Knowledge repository"><br><sub><b>Repository</b>: indexed documents with status, chunk counts, preview, reprocess and delete.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/ingestion.png" alt="Ingestion centre"><br><sub><b>Ingestion</b>: drag-and-drop upload with per-document pipeline status.</sub></td>
    <td><img src="docs/screenshots/analytics.png" alt="Analytics and evaluation"><br><sub><b>Analytics</b>: evaluation averages, per-request latency and daily query volume.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/observability.png" alt="Observability traces"><br><sub><b>Observability</b>: request traces with the chunks used and retrieval vs. generation latency.</sub></td>
    <td><img src="docs/screenshots/settings.png" alt="Settings"><br><sub><b>Settings</b>: the active runtime configuration, read from the API.</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/screenshots/overview-light.png" alt="Overview in light theme" width="50%"><br><sub><b>Light theme</b>: follows the system preference and can be toggled from the sidebar.</sub></td>
  </tr>
</table>

<sub>All screenshots come from a local instance configured like the deployment (Groq
`openai/gpt-oss-120b`, 10 MB and 600-chunk upload limits), with five sample documents about a
fictional company indexed and eight questions asked: five answerable from the documents, two they
cannot answer (declined) and one prompt-injection attempt (rejected). The figures shown are real measurements from that
session, not mock data: retrieval took about 0.4 s and generation 0.5–1.7 s per question.</sub>

## Design decisions

**Hybrid retrieval instead of vectors alone.** Embeddings match meaning but miss exact
identifiers (policy numbers, product codes); BM25 does the opposite. Fusing the two *rankings* with
RRF (`Σ 1/(60 + rank)`) avoids normalising two incomparable score scales. A cross-encoder then
reads the query and passage together, which is far more precise than comparing two independent
embeddings. It only runs on 20 candidates, so the cost stays bounded.

**Calibrated relevance.** The cross-encoder outputs unbounded logits; they're passed through a
logistic function so the relevance on each citation is a real 0–1 probability, and the
context-precision metric is meaningful. An earlier version rendered raw logits as "728%".

**Citations can't drift.** The prompt's numbered sources and the citation objects returned to the
client are built from the same ordered list in one function, so `[n]` in the answer always
refers to citation *n*.

**Strict vs. opportunistic providers.** A provider you configured explicitly (OpenAI, Groq)
surfaces its errors, because silently degrading would hide a broken key. A local Ollama server is
tried opportunistically with a 2-second connect timeout, so a fresh clone works with no setup at all.

**Evaluation on every answer, without extra LLM calls.** The faithfulness and relevancy scores are
lexical heuristics in the spirit of RAGAS. They're cheap enough to run on every request and good
for trends; they're deliberately not presented as judged evaluation.

**No invented numbers in the UI.** When the backend has no data, the API returns `null` and the
UI shows an empty state. A setting that isn't implemented isn't displayed.

**Off the request path.** Ingestion runs as a background task, with status the UI polls.
Persisting messages, traces and scores happens after the response is sent.

## Getting started

**Requirements:** Python 3.11 and Node.js 20+. For real answers, a free
[Groq](https://console.groq.com) key or a local [Ollama](https://ollama.com) server. Without
either, METIS runs in demo mode with a templated answer that lists the retrieved passages.

```bash
git clone https://github.com/dahiya-lakshay/metis.git && cd metis

# Backend
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set GROQ_API_KEY, or run `ollama pull llama3.2:3b`
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend (second terminal)
cd frontend
npm ci
npm run dev                   # http://127.0.0.1:5173 (proxies /api to port 8000)
```

The first start downloads the embedding and reranking models (about 180 MB). Interactive API
documentation is served at <http://127.0.0.1:8000/api/docs>.

### Try the API

```bash
curl -F "file=@docs/ARCHITECTURE.md" http://127.0.0.1:8000/api/v1/ingest/upload

curl -N http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "How are dense and BM25 results combined?", "top_k": 5}'
```

The stream always has this shape (values elided):

```text
data: {"type": "citations", "conversation_id": "…", "citations": [{"id": "…", "document_id": "…", "document_name": "ARCHITECTURE.md", "page_number": 1, "section": null, "excerpt": "…", "relevance_score": 0.0–1.0, "chunk_index": …}, …]}
data: {"type": "token", "content": "…"}
data: {"type": "token", "content": "…"}
data: {"type": "done", "latency_ms": …, "model": "openai | groq | ollama | mock"}
```

### Configuration

Every backend setting is an environment variable, documented in
[`backend/.env.example`](backend/.env.example). The ones you're most likely to change:

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` / `OPENAI_API_KEY` | Hosted LLM (OpenAI takes priority) | unset |
| `ENABLE_OLLAMA`, `OLLAMA_MODEL` | Local fallback when no key is set | `true`, `llama3.2:3b` |
| `DATABASE_URL` | SQLAlchemy URL for metadata | `sqlite+aiosqlite:///./data/metis.db` |
| `CHROMA_PERSIST_DIR`, `UPLOAD_DIR` | Vector store and upload locations | `./data/chroma`, `./data/uploads` |
| `TOP_K_RETRIEVAL`, `TOP_K_RERANK` | Candidates fetched / passages kept | `20`, `5` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Chunk window and overlap, in embedding-model tokens | `230`, `40` |
| `CORS_ORIGINS` | Allowed frontend origins | `http://localhost:5173,…` |

The frontend reads `VITE_API_BASE_URL` at build time; leave it unset for local development.

## Quality

```bash
cd backend  && pip install -r requirements-dev.txt && ruff check app tests && pytest
cd frontend && npm run lint && npm run build
```

- **44 tests**, in three layers: unit tests for the pipeline (RRF, BM25, chunk windows and
  overlap, guardrails, PII masking, citation numbering, provider priority, score bounds), API
  contract tests for the shapes the frontend depends on (SSE event order, analytics series,
  conversation lifecycle, feedback, deletion), and regression tests for fixed bugs.
- **Hermetic**: `tests/conftest.py` points storage at a temporary directory and disables every
  LLM provider, so the suite never touches `backend/data` or your keys, and passes on a clean
  checkout.
- **CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull
  request to `main` and `develop`: ESLint, `tsc` + Vite build, ruff, pytest from the real
  `requirements.txt`, and a Docker image build.

## Deployment

Both halves run on free tiers with no paid services:

| Part | Host | Configuration |
|---|---|---|
| API | Render (Docker, 512 MB, 0.1 CPU) | [`render.yaml`](render.yaml) Blueprint builds [`backend/Dockerfile`](backend/Dockerfile); `GROQ_API_KEY` and `CORS_ORIGINS` are set in the dashboard. Steps in [`backend/README.md`](backend/README.md). |
| UI | Vercel | Root directory `frontend`; `VITE_API_BASE_URL=https://<service>.onrender.com/api/v1`. [`vercel.json`](frontend/vercel.json) rewrites routes to the SPA. |

Memory is the tight constraint on the free instance (512 MB). The models run on ONNX Runtime
rather than PyTorch, and the API runs one model inference at a time in small batches, so indexing
and answering never reach their memory peaks together; uploads are size-checked before they are
read. The image also caps malloc arenas and inference threads. The Blueprint caps uploads at 10 MB and
600 chunks per document (about 12 minutes of indexing at 0.1 CPU), and indexing runs off the
event loop, so the API keeps answering while a document is processed. Free instances sleep after
15 minutes idle, so the first request after a pause waits for a cold start, and they have no
persistent disk, so documents and history reset on restart.

## Repository layout

```
backend/
  app/
    api/v1/endpoints/   chat · ingest · documents · analytics · health · settings
    core/               configuration, database models, logging
    models/schemas.py   Pydantic request/response contracts
    services/           ingestion · retrieval · generation · guardrails · evaluation · observability
  tests/                unit, API-contract and regression tests
frontend/
  src/
    pages/              Overview · Assistant · Repository · Ingestion · Analytics · Observability · Settings
    components/         layout shell and shared UI
    services/api.ts     typed REST + SSE client
    types/index.ts      types mirroring the backend schemas
docs/
  ARCHITECTURE.md       design of each pipeline stage, data model, API
  screenshots/          images used in this README
  report/               project report
  demo/                 video demonstration
```

## Limitations and next steps

Known trade-offs in the current version, and what would come next:

| Limitation | Next step |
|---|---|
| BM25 rescores dense candidates instead of searching the whole corpus | A corpus-wide sparse index (BM25/SPLADE) fused with dense search |
| Evaluation scores are lexical heuristics | LLM-as-judge on a labelled question set, measuring retrieval recall |
| Guardrails are pattern-based | A classifier-based safety model; PII masking at ingestion time |
| Chunks ignore sentence and section boundaries | Structure-aware chunking; OCR for scanned PDFs |
| Legacy `.doc` is accepted but parsed with the DOCX reader | A dedicated converter, or rejecting `.doc` at upload |
| Single tenant, no authentication | User accounts with access control enforced as retrieval filters |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branching model, commit conventions and checks.

## License

Released under the [MIT License](LICENSE).
