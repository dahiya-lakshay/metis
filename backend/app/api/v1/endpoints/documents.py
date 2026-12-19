"""
Document repository API endpoints.
"""
import os
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select, delete, func

from app.core.database import DocumentRecord, async_session_maker
from app.core.config import settings
from app.core.logging import logger

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("")
async def list_documents(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: Optional[str] = None,
    file_type: Optional[str] = None,
    search: Optional[str] = None,
):
    """List all documents with optional filtering."""
    async with async_session_maker() as session:
        query = select(DocumentRecord)

        if status:
            query = query.where(DocumentRecord.status == status)
        if file_type:
            query = query.where(DocumentRecord.file_type == file_type)
        if search:
            query = query.where(DocumentRecord.original_filename.ilike(f"%{search}%"))

        # Count total
        count_query = select(func.count()).select_from(query.subquery())
        total_result = await session.execute(count_query)
        total = total_result.scalar() or 0

        # Paginated results
        result = await session.execute(
            query.order_by(DocumentRecord.upload_timestamp.desc())
            .limit(limit)
            .offset(offset)
        )
        docs = result.scalars().all()

        return {
            "documents": [
                {
                    "id": d.id,
                    "filename": d.original_filename,
                    "file_type": d.file_type,
                    "file_size": d.file_size,
                    "status": d.status,
                    "error_message": d.error_message,
                    "chunk_count": d.chunk_count,
                    "page_count": d.page_count,
                    "upload_timestamp": d.upload_timestamp.isoformat() if d.upload_timestamp else None,
                    "indexed_timestamp": d.indexed_timestamp.isoformat() if d.indexed_timestamp else None,
                }
                for d in docs
            ],
            "total": total,
            "limit": limit,
            "offset": offset,
        }


@router.get("/{doc_id}")
async def get_document(doc_id: str):
    """Get a specific document's details."""
    async with async_session_maker() as session:
        doc = await session.get(DocumentRecord, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        return {
            "id": doc.id,
            "filename": doc.original_filename,
            "file_type": doc.file_type,
            "file_size": doc.file_size,
            "status": doc.status,
            "error_message": doc.error_message,
            "chunk_count": doc.chunk_count,
            "page_count": doc.page_count,
            "upload_timestamp": doc.upload_timestamp.isoformat() if doc.upload_timestamp else None,
            "indexed_timestamp": doc.indexed_timestamp.isoformat() if doc.indexed_timestamp else None,
            "metadata": doc.metadata_json or {},
        }


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its embeddings from ChromaDB."""
    async with async_session_maker() as session:
        doc = await session.get(DocumentRecord, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        # Remove from ChromaDB
        try:
            from app.core.database import get_chroma_collection
            collection = get_chroma_collection()
            existing = collection.get(where={"document_id": doc_id})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
        except Exception as e:
            # A vector-store failure must not block removing the document record.
            logger.warning(f"Could not remove chunks for document {doc_id}: {e}")

        # Remove file from disk
        file_path = os.path.join(settings.upload_dir, doc.filename)
        if os.path.exists(file_path):
            os.remove(file_path)

        # Delete from DB
        await session.execute(
            delete(DocumentRecord).where(DocumentRecord.id == doc_id)
        )
        await session.commit()

    return {"message": f"Document '{doc.original_filename}' deleted successfully"}


@router.get("/{doc_id}/preview")
async def preview_document(doc_id: str, limit: int = 20):
    """Get a preview of a document's indexed chunks from the vector store."""
    async with async_session_maker() as session:
        doc = await session.get(DocumentRecord, doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

    from app.core.database import get_chroma_collection
    collection = get_chroma_collection()
    result = collection.get(
        where={"document_id": doc_id},
        include=["documents", "metadatas"],
    )

    rows = sorted(
        zip(result["ids"], result["documents"], result["metadatas"]),
        key=lambda r: r[2].get("chunk_index", 0),
    )

    chunks = [
        {
            "index": meta.get("chunk_index", i),
            "content": text,
            "page_number": meta.get("page_number"),
            "section": meta.get("section"),
        }
        for i, (_, text, meta) in enumerate(rows[:limit])
    ]

    return {
        "id": doc.id,
        "filename": doc.original_filename,
        "file_type": doc.file_type,
        "chunks": chunks,
        "total_chunks": len(rows),
    }
