"""
PEARSON Document Processor
Handles PDF and DOCX ingestion, text extraction, and semantic chunking.
"""

import re
import io
import logging
from pathlib import Path
from typing import Optional

from app.core.config import settings

logger = logging.getLogger(__name__)


def detect_document_type(filename: str, text_sample: str) -> str:
    """
    Heuristically classify the document type for routing and metadata.
    Add more patterns as the platform matures.
    """
    name_lower = filename.lower()
    text_lower = text_sample.lower()

    patterns = {
        "spa": ["share purchase agreement", "purchase agreement", "sale and purchase"],
        "credit_agreement": ["credit agreement", "facility agreement", "loan agreement", "senior facility"],
        "due_diligence": ["due diligence", "legal due diligence", "financial due diligence", "ldd", "fdd"],
        "financial_statements": ["financial statements", "balance sheet", "profit and loss", "annual accounts"],
        "nda": ["non-disclosure", "confidentiality agreement", "nda"],
        "employment": ["employment agreement", "service agreement", "management agreement"],
        "commercial_contract": ["supply agreement", "distribution agreement", "licence agreement"],
        "regulatory_filing": ["filing", "regulatory", "merger notification", "ec merger"],
    }

    for doc_type, keywords in patterns.items():
        for kw in keywords:
            if kw in name_lower or kw in text_lower:
                return doc_type

    return "unknown"


def chunk_text(
    text: str,
    chunk_size: int = None,
    overlap: int = None,
    metadata: dict = None,
) -> list[dict]:
    """
    Semantically-aware chunking:
    1. Split on natural boundaries (paragraphs, headings)
    2. Merge small chunks up to chunk_size
    3. Add overlap for context continuity
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap or settings.CHUNK_OVERLAP
    metadata = metadata or {}

    # Split on double newlines (paragraph boundaries)
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]

    chunks = []
    current_chunk = []
    current_size = 0

    for para in paragraphs:
        para_size = len(para.split())

        if current_size + para_size > chunk_size and current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append(chunk_text)
            # Overlap: keep last N words of previous chunk
            overlap_words = " ".join(current_chunk).split()[-overlap:]
            current_chunk = [" ".join(overlap_words)]
            current_size = len(overlap_words)

        current_chunk.append(para)
        current_size += para_size

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return [
        {
            "text": chunk,
            "metadata": {**metadata, "chunk_index": i},
        }
        for i, chunk in enumerate(chunks)
    ]


async def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text from PDF with page-level metadata."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages.append({"text": text, "page": page_num + 1})

    doc.close()
    return pages


async def extract_text_from_docx(file_bytes: bytes) -> list[dict]:
    """Extract text from DOCX with paragraph metadata."""
    try:
        from docx import Document
    except ImportError:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx")

    doc = Document(io.BytesIO(file_bytes))
    text = "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{"text": text, "page": 1}]


async def process_document(
    file_bytes: bytes,
    filename: str,
    document_id: str,
    deal_id: str,
) -> tuple[list[dict], str, int]:
    """
    Full processing pipeline:
    extract → detect type → chunk → return chunks ready for embedding.

    Returns: (chunks, document_type, page_count)
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        pages = await extract_text_from_pdf(file_bytes, filename)
    elif suffix in (".docx", ".doc"):
        pages = await extract_text_from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    if not pages:
        raise ValueError(f"No text could be extracted from {filename}")

    # Detect document type from first 2000 chars
    full_text_sample = " ".join(p["text"] for p in pages[:3])[:2000]
    doc_type = detect_document_type(filename, full_text_sample)

    # Chunk each page
    all_chunks = []
    for page in pages:
        page_chunks = chunk_text(
            page["text"],
            metadata={
                "document_name": filename,
                "document_type": doc_type,
                "document_id": document_id,
                "deal_id": deal_id,
                "page": page["page"],
            },
        )
        all_chunks.extend(page_chunks)

    return all_chunks, doc_type, len(pages)
