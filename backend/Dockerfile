FROM python:3.11-slim

# Run as an unprivileged user (uid 1000, which some hosts such as Hugging Face
# Spaces require), owning the app, its data directory and the model cache.
RUN useradd --create-home --uid 1000 user
# Sized for small hosts (Render free: 512 MB, 0.1 CPU): glibc would give every
# worker thread its own malloc arena, and one inference thread matches the CPU
# share.
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    MALLOC_ARENA_MAX=2 \
    INFERENCE_THREADS=1

WORKDIR /home/user/app
# WORKDIR is created as root; hand the app and data directories to the runtime user.
RUN mkdir -p data/chroma data/uploads && chown -R user:user /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER user

# Bake the ONNX embedding and reranking models into the image so a cold start
# does not download them.
RUN python -c "from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('sentence-transformers/all-MiniLM-L6-v2'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user . .

# Hosts inject the port to bind through $PORT (Render, Cloud Run, Koyeb);
# 7860 is the Hugging Face Spaces default.
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
