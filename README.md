# METIS — Enterprise Knowledge Intelligence

METIS is an enterprise GenAI knowledge intelligence platform built with **FastAPI**, **ChromaDB**, **SentenceTransformers**, and **React + TypeScript**. It ingests structured and unstructured documents, indexes hybrid dense + lexical representations, executes grounded RAG with verifiable citations, enforces input/output guardrails, and exposes full request observability.

## Architecture

```
Documents (PDF / DOCX / TXT / MD)
   │
   ▼
Ingestion Pipeline (extract -> recursive chunking -> embeddings)
   │
   ▼
Storage Layer (ChromaDB Vector Store + SQLite Metadata)
   │
   ▼
Hybrid Retrieval (Dense Vector + BM25 + RRF + Cross-Encoder Reranking)
   │
   ▼
Guardrails & Generation (Prompt-injection / PII checks -> SSE Streaming + Citations)
   │
   ▼
Observability & Evaluation (Request Traces, Latency Breakdown, Analytics)
```

## Quickstart (Local Development)

### 1. Backend (FastAPI)
```bash
cd backend
cp .env.example .env
python3.11 -m pip install -r requirements.txt
python3.11 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```

## Testing & CI
```bash
# Backend unit & API tests
cd backend && python3.11 -m pytest tests/ -v

# Frontend type-check & production bundle
cd frontend && npm run build
```

## Free ($0) Production Deployment

The backend loads `torch` + `sentence-transformers` + a cross-encoder reranker in memory, so it
needs a host with real RAM — not a typical 256–512MB free-tier container. The combination below
is the one that actually fits within free limits.

### Backend → Hugging Face Spaces (Docker SDK)
Free CPU tier gives 2 vCPU / 16GB RAM, enough for the full retrieval stack without OOMing.
`backend/Dockerfile` and `backend/README.md` (with the required Spaces frontmatter) are already
set up — see the deploy steps in `backend/README.md`. In short:
1. Create a Docker-SDK Space at huggingface.co/new-space.
2. Push `backend/`'s contents to the Space's git remote.
3. In the Space's **Settings → Variables and secrets**, set `CORS_ORIGINS` to your frontend's URL
   and `GROQ_API_KEY` (free, from console.groq.com) so it generates real answers — Ollama is
   local-only and isn't a fit for this container.
4. Free tier sleeps on idle; first request after a while takes ~30-50s to wake up. Storage is
   ephemeral (uploads/chat history reset on restart) unless you pay for persistent storage.

### Frontend → Vercel
`frontend/vercel.json` already handles SPA routing (so routes like `/assistant` work on direct
load/refresh, not just client-side navigation).
1. Import the repo at vercel.com/new, set **Root Directory** to `frontend`.
2. Set the env var `VITE_API_BASE_URL` to your Space's URL + `/api/v1`
   (e.g. `https://your-space-name.hf.space/api/v1`).
3. Deploy. Local dev doesn't need this var — Vite's dev proxy handles `/api` already.

### Zero-infrastructure alternative
Don't want public hosting at all? Just run both halves locally (see Quickstart above) — nothing
to deploy, nothing that sleeps, no ephemeral-storage surprises. Shareable by sending the repo,
not a URL.
