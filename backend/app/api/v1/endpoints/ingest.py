"""
Document ingestion API endpoint.
Handles file upload, processing pipeline trigger, and status polling.
"""
import os
import uuid
from pathlib import Path
from datetime import datetime
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks

from app.core.config import settings
from app.core.database import DocumentRecord, async_session_maker
from app.core.logging import logger
from app.services.ingestion import process_document

router = APIRouter(prefix="/ingest", tags=["ingestion"])

SUPPORTED_TYPES = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/msword": "doc",
    "text/plain": "txt",
    "text/markdown": "md",
    "application/octet-stream": "txt",  # fallback for unknown
}

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown"}

MAX_FILE_SIZE = settings.max_file_size_mb * 1024 * 1024


def _too_large(file: UploadFile) -> bool:
    """Size check from the spooled upload, before its bytes are read into memory."""
    return file.size is not None and file.size > MAX_FILE_SIZE


@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload a single document and trigger background ingestion."""
    # Validate file
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    # Check the size before reading the file into memory.
    if _too_large(file):
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.max_file_size_mb}MB"
        )
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.max_file_size_mb}MB"
        )

    # Generate document ID and save file
    doc_id = str(uuid.uuid4())
    file_type = file_ext.lstrip(".")
    upload_path = os.path.join(settings.upload_dir, f"{doc_id}{file_ext}")

    os.makedirs(settings.upload_dir, exist_ok=True)
    with open(upload_path, "wb") as f:
        f.write(content)

    # Create DB record
    async with async_session_maker() as session:
        doc = DocumentRecord(
            id=doc_id,
            filename=f"{doc_id}{file_ext}",
            original_filename=file.filename,
            file_type=file_type,
            file_size=len(content),
            status="uploaded",
            upload_timestamp=datetime.utcnow(),
        )
        session.add(doc)
        await session.commit()

    # Trigger background processing
    background_tasks.add_task(
        process_document,
        doc_id=doc_id,
        file_path=upload_path,
        file_type=file_type,
        original_filename=file.filename,
    )

    logger.info(f"Document uploaded: {file.filename} ({doc_id})")

    return {
        "id": doc_id,
        "filename": file.filename,
        "file_size": len(content),
        "file_type": file_type,
        "status": "uploaded",
        "message": f"Document '{file.filename}' uploaded successfully. Processing will begin shortly.",
    }


@router.post("/upload-multiple")
async def upload_multiple_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    """Upload multiple documents at once."""
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 files per upload")

    results = []
    for file in files:
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in SUPPORTED_EXTENSIONS:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": f"Unsupported file type '{file_ext}'",
            })
            continue

        content = None if _too_large(file) else await file.read()
        if content is None or len(content) > MAX_FILE_SIZE:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": f"File too large (max {settings.max_file_size_mb}MB)",
            })
            continue

        doc_id = str(uuid.uuid4())
        file_type = file_ext.lstrip(".")
        upload_path = os.path.join(settings.upload_dir, f"{doc_id}{file_ext}")

        os.makedirs(settings.upload_dir, exist_ok=True)
        with open(upload_path, "wb") as f:
            f.write(content)

        async with async_session_maker() as session:
            doc = DocumentRecord(
                id=doc_id,
                filename=f"{doc_id}{file_ext}",
                original_filename=file.filename,
                file_type=file_type,
                file_size=len(content),
                status="uploaded",
                upload_timestamp=datetime.utcnow(),
            )
            session.add(doc)
            await session.commit()

        background_tasks.add_task(
            process_document,
            doc_id=doc_id,
            file_path=upload_path,
            file_type=file_type,
            original_filename=file.filename,
        )

        results.append({
            "id": doc_id,
            "filename": file.filename,
            "file_size": len(content),
            "status": "uploaded",
        })

    return {"uploads": results, "total": len(files)}


@router.get("/status/{doc_id}")
async def get_ingestion_status(doc_id: str):
    """Get the processing status of a document."""
    async with async_session_maker() as session:
        doc = await session.get(DocumentRecord, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        # Calculate progress based on status
        progress_map = {
            "uploaded": 0.1,
            "processing": 0.3,
            "chunking": 0.5,
            "embedding": 0.8,
            "indexed": 1.0,
            "failed": 0.0,
        }

        status_msg_map = {
            "uploaded": "Document queued for processing",
            "processing": "Extracting text from document",
            "chunking": "Splitting document into chunks",
            "embedding": "Generating semantic embeddings",
            "indexed": "Document indexed and ready",
            "failed": f"Processing failed: {doc.error_message}",
        }

        return {
            "document_id": doc_id,
            "status": doc.status,
            "progress": progress_map.get(doc.status, 0),
            "message": status_msg_map.get(doc.status, ""),
            "chunk_count": doc.chunk_count,
            "page_count": doc.page_count,
            "error": doc.error_message,
        }


@router.post("/reprocess/{doc_id}")
async def reprocess_document(doc_id: str, background_tasks: BackgroundTasks):
    """Reprocess a document (e.g., after failure)."""
    async with async_session_maker() as session:
        doc = await session.get(DocumentRecord, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        file_path = os.path.join(settings.upload_dir, doc.filename)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Original file not found")

        from sqlalchemy import update
        await session.execute(
            update(DocumentRecord)
            .where(DocumentRecord.id == doc_id)
            .values(status="uploaded", error_message=None, chunk_count=0)
        )
        await session.commit()

    background_tasks.add_task(
        process_document,
        doc_id=doc_id,
        file_path=file_path,
        file_type=doc.file_type,
        original_filename=doc.original_filename,
    )

    return {"message": f"Reprocessing started for document {doc_id}"}
