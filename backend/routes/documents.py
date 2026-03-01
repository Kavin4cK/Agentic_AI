"""
AI Travel Concierge – Document API Routes
Handles document upload for RAG and document management.
"""

import os
import uuid

from fastapi import APIRouter, HTTPException, UploadFile, File

from rag.engine import get_rag_engine
from database import add_document, get_documents, delete_document as db_delete_document
from config import get_settings
from monitoring.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/documents", tags=["Documents"])

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".csv"}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document for RAG-based context retrieval."""
    settings = get_settings()

    # Validate file type
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    # Read file content
    content = await file.read()

    # Validate file size
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {size_mb:.1f}MB. Maximum: {settings.max_upload_size_mb}MB",
        )

    # Decode text
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = content.decode("latin-1")
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Could not decode file. Please upload a UTF-8 text file.",
            )

    if not text.strip():
        raise HTTPException(status_code=400, detail="File is empty.")

    # Save to uploads directory
    os.makedirs(settings.upload_dir, exist_ok=True)
    doc_id = str(uuid.uuid4())
    save_path = os.path.join(settings.upload_dir, f"{doc_id}{ext}")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(text)

    # Ingest into RAG
    rag_engine = get_rag_engine()
    result = rag_engine.ingest_text(text, file.filename or "unknown", doc_id)

    # Save to database
    await add_document(
        doc_id=doc_id,
        filename=file.filename or "unknown",
        file_type=ext,
        file_size=len(content),
        chunk_count=result["chunk_count"],
    )

    logger.info(
        f"Document uploaded: {file.filename}, {len(content)} bytes, "
        f"{result['chunk_count']} chunks"
    )

    return {
        "id": doc_id,
        "filename": file.filename,
        "file_type": ext,
        "file_size": len(content),
        "chunk_count": result["chunk_count"],
        "message": "Document uploaded and indexed successfully",
    }


@router.get("/")
async def list_documents():
    """List all uploaded documents."""
    documents = await get_documents()
    rag_engine = get_rag_engine()
    stats = rag_engine.get_stats()
    return {
        "documents": documents,
        "rag_stats": stats,
    }


@router.delete("/{document_id}")
async def remove_document(document_id: str):
    """Delete a document and remove its chunks from the vector store."""
    # Remove from vector store
    rag_engine = get_rag_engine()
    rag_engine.delete_document(document_id)

    # Remove from database
    await db_delete_document(document_id)

    # Remove file
    settings = get_settings()
    for ext in SUPPORTED_EXTENSIONS:
        path = os.path.join(settings.upload_dir, f"{document_id}{ext}")
        if os.path.exists(path):
            os.remove(path)
            break

    logger.info(f"Document deleted: {document_id}")
    return {"message": "Document deleted successfully"}
