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
- **Frontend**: Deploy `frontend/` to **Vercel** or **Cloudflare Pages** (set `VITE_API_URL` / proxy rewrite to backend URL).
- **Backend**: Deploy `backend/` to **Hugging Face Spaces (Docker SDK)** — includes 16 GB RAM and 2 vCPU on the free tier, sufficient for PyTorch + `all-MiniLM-L6-v2` + ChromaDB without OOM errors.
