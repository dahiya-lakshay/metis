FROM python:3.11-slim

# Hugging Face Spaces runs containers as uid 1000, so the app, its data
# directory and the model cache must be owned by that user.
RUN useradd --create-home --uid 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /home/user/app
# WORKDIR is created as root; hand the app and data directories to the runtime user.
RUN mkdir -p data/chroma data/uploads && chown -R user:user /home/user/app

COPY --chown=user requirements.txt .

# CPU-only torch wheel: keeps the image small and avoids CUDA libraries that
# a free CPU host cannot use.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

USER user

# Bake the embedding and reranking models into the image so a cold start
# does not download them.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user . .

# Hugging Face Spaces' Docker SDK expects the app on port 7860.
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
