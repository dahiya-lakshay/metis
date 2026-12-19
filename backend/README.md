---
title: METIS Backend
emoji: 🧠
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# METIS Backend

FastAPI RAG backend for METIS — hybrid retrieval, citation grounding, guardrails, and evaluation.

## Deploying this to Hugging Face Spaces

This folder is a self-contained Docker app. To deploy it as its own Space:

1. Create a new Space at huggingface.co/new-space — pick **Docker** as the SDK.
2. Push the contents of this `backend/` folder to the Space's git repo (the Space gives you a git remote on creation):
   ```bash
   cd backend
   git init
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   git add -A
   git commit -m "Deploy METIS backend"
   git push space main
   ```
3. In the Space's **Settings → Variables and secrets**, set:
   - `CORS_ORIGINS` — your deployed frontend's URL (e.g. `https://your-app.vercel.app`)
   - `GROQ_API_KEY` — a free key from console.groq.com, so the Space actually generates real answers (Ollama is local-only and won't run usefully in this container; Groq is the zero-budget option for a public deployment)
4. The Space builds and starts automatically. First request after idle may take ~30-50s (free tier sleeps).

**Storage note:** the free tier's filesystem is ephemeral — uploaded documents, chat history, and evaluation metrics reset whenever the Space restarts or redeploys. Fine for a demo; for persistence you'd need a paid persistent-storage upgrade or an external database.
