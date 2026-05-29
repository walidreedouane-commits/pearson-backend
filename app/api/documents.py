"""
PEARSON — Documents API
Upload, process, and manage transaction documents.
"""

import uuid
import logging
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from pydantic import BaseModel

from app.core.config import settings
from app.core.vector_store import upsert_chunks, delete_document_chunks
from app.services.document_processor import process_document

logger = logging.getLogger(__name__)
router = APIRouter()


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    document_type: str
    chunks_indexed: int
    page_count: int
    status: str


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    document_type: str
    chunks_indexed: int
    page_count: int


# In-memory document registry (replace with PostgreSQL in production)
_document_registry: dict[str, dict] = {}


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    deal_id: str = Form(...),
    file: UploadFile = File(...),
):
    """Upload and index a transaction document."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    suffix = file.filename.lower().split(".")[-1]
    if suffix not in ("pdf", "docx", "doc"):
        raise HTTPException(400, f"Unsupported file type: .{suffix}. Use PDF or DOCX.")

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(413, f"File too large ({size_mb:.1f}MB). Maximum: {settings.MAX_FILE_SIZE_MB}MB")

    document_id = str(uuid.uuid4())

    try:
        chunks, doc_type, page_count = await process_document(
            file_bytes=content,
            filename=file.filename,
            document_id=document_id,
            deal_id=deal_id,
        )

        chunks_indexed = await upsert_chunks(
            chunks=chunks,
            deal_id=deal_id,
            document_id=document_id,
        )

        # Store in registry
        _document_registry[document_id] = {
            "document_id": document_id,
            "deal_id": deal_id,
            "filename": file.filename,
            "document_type": doc_type,
            "chunks_indexed": chunks_indexed,
            "page_count": page_count,
        }

        logger.info(f"Indexed {file.filename}: {chunks_indexed} chunks, type={doc_type}")

        return DocumentResponse(
            document_id=document_id,
            filename=file.filename,
            document_type=doc_type,
            chunks_indexed=chunks_indexed,
            page_count=page_count,
            status="indexed",
        )

    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        logger.error(f"Document processing failed: {e}")
        raise HTTPException(500, f"Processing failed: {str(e)}")


@router.get("/deal/{deal_id}", response_model=list[DocumentListItem])
async def list_deal_documents(deal_id: str):
    """List all documents indexed for a deal."""
    docs = [
        DocumentListItem(**doc)
        for doc in _document_registry.values()
        if doc["deal_id"] == deal_id
    ]
    return docs


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """Remove a document and its indexed chunks."""
    if document_id not in _document_registry:
        raise HTTPException(404, "Document not found")

    await delete_document_chunks(document_id)
    del _document_registry[document_id]

    return {"status": "deleted", "document_id": document_id}
