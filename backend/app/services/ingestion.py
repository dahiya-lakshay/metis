"""
Document ingestion pipeline:
Parse → Clean → Chunk → Embed → Store in ChromaDB
"""
import time
import asyncio
import threading
from typing import List, Dict, Any, Tuple
from datetime import datetime

from sqlalchemy import update

from app.core.config import settings
from app.core.logging import logger
from app.core.database import (
    DocumentRecord, get_chroma_collection, async_session_maker
)


# ─── Text Extraction ─────────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from PDF, returning list of page dicts."""
    try:
        import pypdf
        pages = []
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({
                        "page_number": i + 1,
                        "text": text.strip(),
                        "metadata": {"page": i + 1},
                    })
        return pages
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return []


def extract_text_from_docx(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from DOCX."""
    try:
        from docx import Document
        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        text = "\n".join(full_text)
        return [{"page_number": 1, "text": text, "metadata": {}}]
    except Exception as e:
        logger.error(f"DOCX extraction failed: {e}")
        return []


def extract_text_from_txt(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from plain text file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return [{"page_number": 1, "text": text.strip(), "metadata": {}}]
    except Exception as e:
        logger.error(f"TXT extraction failed: {e}")
        return []


def extract_text_from_md(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from Markdown file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        # Remove markdown syntax for embedding, keep structure
        return [{"page_number": 1, "text": text.strip(), "metadata": {"format": "markdown"}}]
    except Exception as e:
        logger.error(f"Markdown extraction failed: {e}")
        return []


def extract_text(file_path: str, file_type: str) -> Tuple[List[Dict[str, Any]], int]:
    """Route extraction by file type."""
    ext = file_type.lower()
    if ext in ("pdf",):
        pages = extract_text_from_pdf(file_path)
    elif ext in ("docx", "doc"):
        pages = extract_text_from_docx(file_path)
    elif ext in ("txt", "text"):
        pages = extract_text_from_txt(file_path)
    elif ext in ("md", "markdown"):
        pages = extract_text_from_md(file_path)
    else:
        pages = extract_text_from_txt(file_path)
    return pages, len(pages)


# ─── Chunking ────────────────────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[str]:
    """
    Simple token-aware recursive character text splitter.
    Falls back to word-boundary splitting when sentences are too long.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    # Approximate tokens by words (avg ~1.3 words/token)
    words = text.split()
    target_words = int(chunk_size * 0.75)
    overlap_words = int(chunk_overlap * 0.75)

    if len(words) <= target_words:
        return [text] if text.strip() else []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        if end >= len(words):
            break
        start = end - overlap_words

    return chunks


# ─── Embeddings ──────────────────────────────────────────────────────────────

_embedding_model = None
_embedding_model_lock = threading.Lock()

# Documents are indexed one at a time. Each ingestion holds its extracted text
# and chunks in memory, so this bounds peak memory on small instances, and it
# keeps concurrent uploads from competing for the same CPU.
_ingestion_slot = asyncio.Semaphore(1)

# Chunks embedded and written to the vector store per step. Writing each batch
# as soon as it is embedded keeps memory flat regardless of document size.
INGEST_BATCH_SIZE = 32


def _hub_model_id(name: str) -> str:
    """Accept the short sentence-transformers name (e.g. all-MiniLM-L6-v2)."""
    return name if "/" in name else f"sentence-transformers/{name}"


def get_embedding_model():
    """Load the embedding model once.

    Inference runs on ONNX Runtime (via fastembed) rather than PyTorch: the
    outputs match the sentence-transformers model, at a fraction of the memory
    and image size, so the backend fits on small CPU hosts.
    """
    global _embedding_model
    if _embedding_model is None:
        # Requests and ingestion call this from worker threads; load only once.
        with _embedding_model_lock:
            if _embedding_model is None:
                logger.info(f"Loading embedding model: {settings.local_embedding_model}")
                from fastembed import TextEmbedding
                _embedding_model = TextEmbedding(_hub_model_id(settings.local_embedding_model))
                logger.info("Embedding model loaded")
    return _embedding_model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts."""
    if not texts:
        return []

    if settings.use_local_embeddings or not settings.openai_api_key:
        model = get_embedding_model()
        return [vector.tolist() for vector in model.embed(texts)]
    else:
        # OpenAI embeddings
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        response = client.embeddings.create(
            model=settings.openai_embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]


# ─── Main Ingestion Pipeline ─────────────────────────────────────────────────

async def update_document_status(
    doc_id: str,
    status: str,
    error_message: str = None,
    chunk_count: int = None,
    page_count: int = None,
    indexed_timestamp: datetime = None,
):
    """Update document status in SQLite."""
    async with async_session_maker() as session:
        values: Dict[str, Any] = {"status": status}
        if error_message is not None:
            values["error_message"] = error_message
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if page_count is not None:
            values["page_count"] = page_count
        if indexed_timestamp is not None:
            values["indexed_timestamp"] = indexed_timestamp

        await session.execute(
            update(DocumentRecord)
            .where(DocumentRecord.id == doc_id)
            .values(**values)
        )
        await session.commit()


async def process_document(doc_id: str, file_path: str, file_type: str, original_filename: str):
    """
    Full ingestion pipeline for a single document. Runs in the background
    after upload.

    CPU-bound steps (text extraction, embedding, vector-store writes) run in
    worker threads, so the API keeps answering requests and health checks
    while a large document is indexed.
    """
    async with _ingestion_slot:
        await _process_document(doc_id, file_path, file_type, original_filename)


def _delete_document_chunks(doc_id: str) -> None:
    collection = get_chroma_collection()
    existing = collection.get(where={"document_id": doc_id}, include=[])
    if existing["ids"]:
        collection.delete(ids=existing["ids"])


async def _process_document(doc_id: str, file_path: str, file_type: str, original_filename: str):
    logger.info(f"Starting ingestion for document {doc_id}: {original_filename}")
    start = time.time()

    try:
        # 1. Update status to processing
        await update_document_status(doc_id, "processing")

        # 2. Extract text
        pages, page_count = await asyncio.to_thread(extract_text, file_path, file_type)
        if not pages:
            raise ValueError("No text could be extracted from the document")

        # 3. Update status to chunking
        await update_document_status(doc_id, "chunking", page_count=page_count)

        # 4. Chunk all pages
        all_chunks = []
        all_metadata = []
        global_chunk_idx = 0

        for page in pages:
            page_text = page["text"]
            page_num = page.get("page_number", 1)
            chunks = chunk_text(page_text)

            for chunk in chunks:
                if not chunk.strip():
                    continue
                chunk_id = f"{doc_id}_chunk_{global_chunk_idx}"
                all_chunks.append(chunk)
                all_metadata.append({
                    "document_id": doc_id,
                    "document_name": original_filename,
                    "page_number": page_num,
                    "chunk_index": global_chunk_idx,
                    "chunk_id": chunk_id,
                    "file_type": file_type,
                    "source": original_filename,
                })
                global_chunk_idx += 1
        del pages  # the chunks now hold the text

        if not all_chunks:
            raise ValueError("Document produced no chunks after text extraction")

        limit = settings.max_chunks_per_document
        if limit and len(all_chunks) > limit:
            raise ValueError(
                f"Document is too long for this deployment: {len(all_chunks)} chunks, "
                f"limit {limit}. Split it into smaller documents."
            )

        # 5. Update status to embedding
        await update_document_status(doc_id, "embedding", chunk_count=len(all_chunks))

        # 6. Replace any chunks from an earlier run of this document
        try:
            await asyncio.to_thread(_delete_document_chunks, doc_id)
        except Exception as e:
            logger.warning(f"Could not clear earlier chunks for {doc_id}: {e}")

        # 7. Embed and store batch by batch, so only one batch of vectors is
        #    held in memory at a time.
        collection = get_chroma_collection()
        for i in range(0, len(all_chunks), INGEST_BATCH_SIZE):
            batch = all_chunks[i:i + INGEST_BATCH_SIZE]
            embeddings = await asyncio.to_thread(embed_texts, batch)
            await asyncio.to_thread(
                collection.add,
                ids=[m["chunk_id"] for m in all_metadata[i:i + INGEST_BATCH_SIZE]],
                documents=batch,
                embeddings=embeddings,
                metadatas=all_metadata[i:i + INGEST_BATCH_SIZE],
            )

        # 8. Mark as indexed
        elapsed = round((time.time() - start) * 1000, 2)
        await update_document_status(
            doc_id, "indexed",
            chunk_count=len(all_chunks),
            page_count=page_count,
            indexed_timestamp=datetime.utcnow(),
        )

        logger.info(
            f"Document {doc_id} indexed successfully",
            extra={
                "doc_id": doc_id,
                "chunks": len(all_chunks),
                "pages": page_count,
                "elapsed_ms": elapsed,
            }
        )

    except Exception as e:
        logger.error(f"Ingestion failed for {doc_id}: {e}")
        # Do not leave a partially indexed document searchable.
        try:
            await asyncio.to_thread(_delete_document_chunks, doc_id)
        except Exception as cleanup_error:
            logger.warning(f"Could not remove partial chunks for {doc_id}: {cleanup_error}")
        await update_document_status(doc_id, "failed", error_message=str(e))
        raise
