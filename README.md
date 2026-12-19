# METIS — Enterprise Knowledge Intelligence

METIS answers questions from an organisation's own documents and cites every claim.
It ingests PDF, DOCX, TXT and Markdown files, retrieves the relevant passages with a hybrid
dense + lexical search, and streams a grounded answer with numbered, verifiable sources. When
the documents do not contain the answer, it says so instead of guessing.

![Assistant answering with verified sources](docs/screenshots/assistant.png)

## Features

- **Document ingestion**: page-aware extraction, overlapping chunking and local embeddings,
  with live pipeline status (`processing → chunking → embedding → indexed`).
- **Hybrid retrieval**: dense vector search (ChromaDB) + BM25, fused with Reciprocal Rank
  Fusion and reranked by a cross-encoder.
- **Grounded generation**: answers restricted to retrieved context, inline `[n]` citations that
  always match their source cards, streamed over Server-Sent Events.
- **Free LLM options**: OpenAI, Groq (free tier) or a local Ollama server through one
  OpenAI-compatible client, with a deterministic demo mode when none is configured.
- **Guardrails**: prompt-injection and harmful-request blocking, output validation, PII detection
  and masking.
- **Evaluation**: faithfulness, answer relevancy and context precision scored for every answer.
- **Observability**: per-request traces with retrieval/generation latency, analytics charts,
  component health.
- **Operator console**: React + TypeScript UI with light and dark themes.

## Architecture

```
Documents (PDF / DOCX / TXT / MD)
   │
   ▼
Ingestion        extract text → overlapping chunks → embeddings (all-MiniLM-L6-v2)
   │
   ▼
Storage          ChromaDB vector store (cosine)  +  SQLite metadata, chats, traces
   │
   ▼
Retrieval        dense top-20 → BM25 → Reciprocal Rank Fusion → cross-encoder top-5
   │
   ▼
Generation       input guardrails → grounded prompt → LLM → SSE stream + citations
   │
   ▼
Observability    request traces · latency breakdown · evaluation scores
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design of each stage, the data model
and the API.

| Layer | Technology |
|---|---|
| API | Python 3.11, FastAPI, Pydantic v2, Uvicorn |
| Storage | ChromaDB (vectors), SQLite via async SQLAlchemy (metadata) |
| ML | sentence-transformers (`all-MiniLM-L6-v2`), cross-encoder `ms-marco-MiniLM-L-6-v2`, rank-bm25 |
| LLM | OpenAI SDK against OpenAI, Groq or Ollama |
| Frontend | React 18, TypeScript 5, Vite 6, React Router, Recharts |
| Quality | pytest, ruff, ESLint, `tsc`, GitHub Actions |
| Hosting | Hugging Face Spaces (Docker) + Vercel |

## Screenshots

| Overview | Repository |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Repository](docs/screenshots/repository.png) |
| **Analytics & evaluation** | **Observability** |
| ![Analytics](docs/screenshots/analytics.png) | ![Observability](docs/screenshots/observability.png) |

Screenshots were taken on a local instance with the project's own README files indexed and a
local `llama3.2:3b` model answering through Ollama.

## Getting started

**Requirements:** Python 3.11, Node.js 20+. Optional: a free [Groq](https://console.groq.com)
API key or a local [Ollama](https://ollama.com) server for real answers. Without either, METIS
runs in demo mode and returns a templated response listing the retrieved passages.

### Backend

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu   # optional: smaller CPU-only build
pip install -r requirements.txt
cp .env.example .env            # then set GROQ_API_KEY, or run Ollama locally
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The first start downloads the embedding and reranking models (about 180 MB). Interactive API
docs are served at <http://127.0.0.1:8000/api/docs>.

### Frontend

```bash
cd frontend
npm ci
npm run dev                     # http://127.0.0.1:5173, proxies /api to port 8000
```

### Configuration

All backend settings are environment variables documented in
[`backend/.env.example`](backend/.env.example). The most important:

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` / `OPENAI_API_KEY` | Enable a hosted LLM (OpenAI takes priority) | unset |
| `ENABLE_OLLAMA`, `OLLAMA_MODEL` | Use a local Ollama server when no key is set | `true`, `llama3.2:3b` |
| `DATABASE_URL` | SQLAlchemy URL of the metadata database | `sqlite+aiosqlite:///./data/metis.db` |
| `CHROMA_PERSIST_DIR`, `UPLOAD_DIR` | Vector store and upload locations | `./data/chroma`, `./data/uploads` |
| `CORS_ORIGINS` | Comma-separated frontend origins | `http://localhost:5173,...` |
| `TOP_K_RETRIEVAL`, `TOP_K_RERANK` | Candidates fetched / passages kept | `20`, `5` |

The frontend reads `VITE_API_BASE_URL` at build time (see
[`frontend/.env.example`](frontend/.env.example)); leave it unset for local development.

## Testing

```bash
cd backend
pip install -r requirements-dev.txt
ruff check app tests
pytest -v                       # 44 tests; isolated temp storage, no LLM calls

cd ../frontend
npm run lint
npm run build                   # tsc type-check + production bundle
```

The suite runs against temporary storage with every LLM provider disabled, so it never touches
`backend/data` or your `.env` keys. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))
runs all of the above plus a Docker image build on every push and pull request to `main` and
`develop`.

## Deployment

The backend keeps PyTorch and two transformer models in memory, which needs more RAM than most
free container tiers provide. The free combination that fits:

- **Backend → Hugging Face Spaces (Docker SDK, 16 GB RAM).** [`backend/Dockerfile`](backend/Dockerfile)
  serves on port 7860; [`backend/README.md`](backend/README.md) carries the Space metadata and
  step-by-step instructions. Set `GROQ_API_KEY` and `CORS_ORIGINS` as Space secrets.
- **Frontend → Vercel.** Root directory `frontend`, environment variable
  `VITE_API_BASE_URL=https://<space>.hf.space/api/v1`. [`frontend/vercel.json`](frontend/vercel.json)
  rewrites all routes to the SPA.

Free Spaces sleep when idle (the first request then takes about 30–50 s) and have ephemeral
disks, so uploaded documents and history reset on restart.

## Project structure

```
backend/
  app/
    api/v1/endpoints/   chat, ingest, documents, analytics, health, settings
    core/               configuration, database models, logging
    models/schemas.py   request/response contracts
    services/           ingestion, retrieval, generation, guardrails, evaluation, observability
  tests/                unit and API contract tests
frontend/
  src/
    pages/              Overview, Assistant, Repository, Ingestion, Analytics, Observability, Settings
    components/         layout shell and shared UI
    services/api.ts     typed API client (REST + SSE)
    types/index.ts      types mirroring the backend schemas
docs/                   architecture notes, screenshots, project report (docs/report) and video demo (docs/demo)
```

## Known limitations

- BM25 rescores the dense-search candidates rather than searching the whole corpus.
- Evaluation scores are lexical heuristics, useful for trends but not a substitute for judged
  evaluation.
- Guardrails are pattern-based; reworded attacks can get through.
- Legacy `.doc` files are accepted but parsed with the DOCX reader, which cannot read them.
- Single-tenant: no authentication or per-document access control.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branching model, commit conventions and checks.

## License

Released under the [MIT License](LICENSE).
