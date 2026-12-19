# METIS Backend

FastAPI service for METIS: ingestion, hybrid retrieval, grounded generation, guardrails,
evaluation and observability. See the [project README](../README.md) for the architecture.

## Running in a container

```bash
docker build -t metis-api .
docker run -p 7860:7860 -e GROQ_API_KEY=... metis-api
```

The image runs as an unprivileged user, has the embedding and reranking models baked in, and
binds to `$PORT` when the host provides one (default `7860`).

## Deploying on Render

[`render.yaml`](../render.yaml) at the repository root describes the service:

1. In Render, choose **New → Blueprint** and select this repository.
2. When prompted, set `GROQ_API_KEY` (a free key from console.groq.com) and `CORS_ORIGINS`
   (the deployed frontend's origin, e.g. `https://metis.vercel.app`).
3. Render builds `backend/Dockerfile` and health-checks `/api/v1/health/ping`.

The free instance has 512 MB of memory and 0.1 CPU. Inference runs on ONNX Runtime, which
keeps the service at about 450 MB at peak. The Blueprint limits uploads to 10 MB
(`MAX_FILE_SIZE_MB`) and 600 chunks per document (`MAX_CHUNKS_PER_DOCUMENT`), about 12 minutes
of indexing at that CPU share; longer documents fail with a message asking to split them. Free instances sleep after 15 minutes idle (the
next request waits for a cold start) and have no persistent disk, so uploaded documents,
chat history and evaluation metrics reset on restart.
