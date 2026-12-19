# Architecture

METIS is split into a FastAPI backend that owns all state and a React single-page application
that talks to it only through the versioned `/api/v1` interface.

```
backend/app
├── main.py                 app factory: CORS, X-Response-Time header, error handler, startup
├── api/v1/endpoints/       thin HTTP handlers
├── services/               pipeline logic (no HTTP concerns)
├── core/                   settings, database engines, logging
└── models/schemas.py       Pydantic request/response contracts
```

## 1. Ingestion — `services/ingestion.py`

`POST /ingest/upload` stores the file, creates a `documents` row and schedules ingestion as a
background task, so the request returns immediately. The document moves through
`uploaded → processing → chunking → embedding → indexed` (or `failed` with an error message),
which the UI polls through `GET /ingest/status/{id}`.

| Step | Implementation |
|---|---|
| Extract | PDF page by page (`pypdf`, so chunks keep page numbers), DOCX paragraphs, TXT/Markdown as UTF-8 |
| Chunk | Windows of `CHUNK_SIZE` (230) tokens of the embedding model's own tokenizer, overlapping by `CHUNK_OVERLAP` (40), cut at word boundaries. With the two special tokens a chunk fits all-MiniLM-L6-v2's 256-token input, so no text is silently truncated when embedded. (With OpenAI embeddings, sizes are approximated at 0.75 words per token.) |
| Embed | `all-MiniLM-L6-v2` on ONNX Runtime, or OpenAI embeddings if configured |
| Store | ChromaDB collection (cosine HNSW); reprocessing deletes old chunks first |

Each chunk carries `document_id`, `document_name`, `page_number` and `chunk_index`, which become
its citation.

Ingestion is built to run on a small CPU instance without disturbing the rest of the API:

- **Off the event loop.** Extraction, embedding and vector-store writes run in worker threads
  (`asyncio.to_thread`), so chat requests and health checks are answered while a document is
  indexed. Retrieval in the chat endpoints runs the same way.
- **Flat memory.** Chunks are embedded and written 32 at a time (the model reads them 8 at a time,
  `INFERENCE_BATCH_SIZE`), so only one batch of vectors is held in memory regardless of document
  length. Embedding and reranking share one lock, so an upload being indexed and a question being
  answered never run model inference at the same moment; their memory peaks cannot add up.
  Uploads are size-checked from the spooled file before their bytes are read.
- **One at a time.** Documents are indexed sequentially, which bounds peak memory and keeps
  concurrent uploads from competing for the same CPU.
- **Bounded work.** `MAX_FILE_SIZE_MB` rejects oversized uploads, and `MAX_CHUNKS_PER_DOCUMENT`
  (off by default) rejects documents too long to index in reasonable time. Indexing time follows
  the amount of text, not the file size, so the chunk limit is the one that bounds it.
- **No partial documents.** If indexing fails midway, the chunks already written are removed, so
  a failed document is never partly searchable.

## 2. Hybrid retrieval — `services/retrieval.py`

Dense search handles paraphrase; BM25 handles exact identifiers. The pipeline combines both:

1. **Dense search**: top `TOP_K_RETRIEVAL` (20) chunks by cosine similarity.
2. **BM25** (k1 = 1.5, b = 0.75) over those candidates.
3. **Reciprocal Rank Fusion**: `score(d) = Σ 1 / (60 + rank_r(d))` over the two rankings, which
   avoids mixing incomparable raw scores.
4. **Cross-encoder rerank** with `ms-marco-MiniLM-L-6-v2`; its logit is mapped through the
   logistic function so relevance is a 0–1 probability. It reads the best 12 fused candidates,
   and the top `TOP_K_RERANK` (5, adjustable per request) are kept. If the reranker cannot
   load, the fused order is used.
5. **Confidence**: a passage counts as relevant when its similarity reaches
   `SIMILARITY_THRESHOLD` (0.3) *or* the cross-encoder scores it at least 0.05. The threshold is
   not a hard gate, because a passage that answers a question can sit below it. When nothing is
   relevant, the top 3 dense candidates are passed on flagged `low_confidence`, and the grounded
   prompt lets the model decline. For a follow-up ("why not the other one?") that finds nothing
   relevant on its own, the search is repeated with the previous question prepended.

Each stage is timed and the timings go into the request trace.

## 3. Generation — `services/generation.py`

Retrieved chunks are numbered `[1]…[n]` in a system prompt that restricts the model to the
context, requires citation markers and requires an explicit statement when the context is
insufficient. The last four messages of the conversation are included, with earlier answers
trimmed to 700 characters, since the whole prompt counts against a hosted provider's
tokens-per-minute limit; temperature is 0.1. Citations are
built from the same ordered list as the prompt, so marker `[n]` always refers to citation *n*.

**Provider resolution**, evaluated per request:

| Priority | Provider | Behaviour on failure |
|---|---|---|
| 1 | OpenAI (`OPENAI_API_KEY`) | strict: a plain error notice is shown, details go to the log |
| 2 | Groq (`GROQ_API_KEY`) | strict |
| 3 | Ollama (`ENABLE_OLLAMA`) | opportunistic: 2 s connect timeout, then demo response |
| 4 | Demo response | deterministic text listing the retrieved passages |

**Rate limits.** Hosted providers are called with up to four retries, which wait as the
provider's `retry-after` asks; that rides out a free tier's per-minute token window. If the
limit still holds, the answer is a notice that the model's usage limit is reached, followed by
the top three retrieved passages with their citations, instead of an error.

**Streaming** (`POST /chat/stream`) emits Server-Sent Events in a fixed order:

```
data: {"type": "citations", "citations": [...], "conversation_id": "..."}
data: {"type": "token", "content": "..."}        (repeated)
data: {"type": "done", "latency_ms": 1234.5, "model": "groq"}
```

Messages, the trace and evaluation scores are written in background tasks after the response.

## 4. Guardrails — `services/guardrails.py`

- **Input** (HTTP 400 with a reason): length 3–2000 characters, prompt-injection phrasings
  (“ignore previous instructions”, “you are now a different…”, “jailbreak”, “DAN mode”), and
  requests for weapons, explosives, poison or malware.
- **Output**: empty answers or answers containing blocked patterns are replaced with a safe
  message and the trace is flagged.
- **PII**: e-mail, phone, SSN and card-number detection and masking (`[EMAIL]`, …).

## 5. Evaluation — `services/evaluation.py`

Every answer gets three lexical scores (content words, stop words removed), cheap enough to run
on each request without extra LLM calls:

- **Faithfulness**: `min(1, 1.35 · |answer ∩ context| / |answer|)`; with no context, 1.0 for an
  honest abstention and 0.35 otherwise.
- **Answer relevancy**: `min(1, 0.45 + 0.45 · |query ∩ answer| / |query| + length bonus)`.
- **Context precision**: mean citation relevance.

These are heuristics for spotting trends, not judged evaluation.

## 6. Observability — `services/observability.py`

A `request_traces` row per query stores the query (first 500 characters), chunk counts,
total/retrieval/generation latency, tokens where reported, model, success, error and guardrail
flag. Analytics endpoints aggregate totals, error rate, average latency, a per-request latency
series and daily volume. Averages with no data are returned as `null`, never as invented values.
`GET /health` reports the vector store, embedding model and active LLM provider.

## 7. Data model

| Store | Contents |
|---|---|
| `documents` | filename, type, size, status, error, chunk/page counts, timestamps |
| `conversations` | title (first 60 characters of the first question), timestamps, message count |
| `messages` | role, content, citations (JSON), latency, feedback |
| `request_traces` | per-query latency breakdown, tokens, model, success, guardrail flag |
| `evaluation_results` | faithfulness, answer relevancy, context precision per message |
| ChromaDB `metis_knowledge` | chunk text, embedding, citation metadata |

## 8. REST API (`/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest/upload`, `/ingest/upload-multiple` | Upload and start ingestion |
| GET | `/ingest/status/{id}` | Ingestion progress |
| POST | `/ingest/reprocess/{id}` | Re-run ingestion |
| GET | `/documents`, `/documents/{id}` | List / inspect documents |
| GET | `/documents/{id}/preview` | Indexed chunks of a document |
| DELETE | `/documents/{id}` | Delete a document, its chunks and its file |
| POST | `/chat/stream` | Ask; answer streamed over SSE |
| POST | `/chat/query` | Ask; answer as one JSON response |
| GET / DELETE | `/chat/conversations[/{id}]` | Conversation history |
| POST | `/chat/feedback` | Positive/negative feedback on an answer |
| GET | `/analytics/metrics`, `/traces`, `/latency`, `/volume` | Telemetry |
| GET | `/health`, `/health/ping` | Component health / liveness |
| GET | `/settings` | Active configuration (read-only) |

OpenAPI documentation is served at `/api/docs`.

## 9. Frontend

Seven routes share a sidebar + header shell: Overview, Assistant, Repository, Ingestion,
Analytics, Observability and Settings. `services/api.ts` is the only module that talks to the
backend; `types/index.ts` mirrors the backend schemas so contract drift fails `tsc`. Every
control maps to a real endpoint, and values the backend cannot provide are shown as unavailable.
