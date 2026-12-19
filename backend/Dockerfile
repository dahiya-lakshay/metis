FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# CPU-only torch wheel — keeps the image small and avoids pulling CUDA
# libraries that a free CPU-tier host (e.g. Hugging Face Spaces) can't use.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data/chroma data/uploads

ENV PYTHONUNBUFFERED=1

# Hugging Face Spaces' Docker SDK expects the app on port 7860.
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
