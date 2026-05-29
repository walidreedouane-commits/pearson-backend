"""
PEARSON Vector Store — Qdrant
Manages document chunks, embeddings, and semantic search.
"""

import uuid
import logging
from typing import Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
)

from app.core.config import settings
from app.core.orchestrator import orchestrator

logger = logging.getLogger(__name__)

_client: Optional[AsyncQdrantClient] = None

VECTOR_SIZE = 3072  # text-embedding-3-large


async def init_vector_store():
    global _client
    _client = AsyncQdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY or None,
    )
    collections = await _client.get_collections()
    names = [c.name for c in collections.collections]
    if settings.QDRANT_COLLECTION not in names:
        await _client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info(f"Created Qdrant collection: {settings.QDRANT_COLLECTION}")
    else:
        logger.info(f"Qdrant collection ready: {settings.QDRANT_COLLECTION}")


async def get_client() -> AsyncQdrantClient:
    if _client is None:
        raise RuntimeError("Vector store not initialized. Call init_vector_store() first.")
    return _client


async def upsert_chunks(
    chunks: list[dict],  # [{text, metadata}]
    deal_id: str,
    document_id: str,
) -> int:
    """Embed and store document chunks."""
    client = await get_client()
    texts = [c["text"] for c in chunks]
    embeddings = await orchestrator.embed(texts)

    points = []
    for chunk, embedding in zip(chunks, embeddings):
        point_id = str(uuid.uuid4())
        points.append(PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": chunk["text"],
                "deal_id": deal_id,
                "document_id": document_id,
                "document_name": chunk["metadata"].get("document_name", ""),
                "document_type": chunk["metadata"].get("document_type", ""),
                "page": chunk["metadata"].get("page", 0),
                "chunk_index": chunk["metadata"].get("chunk_index", 0),
            },
        ))

    await client.upsert(
        collection_name=settings.QDRANT_COLLECTION,
        points=points,
    )
    return len(points)


async def semantic_search(
    query: str,
    deal_id: str,
    limit: int = None,
    document_ids: Optional[list[str]] = None,
) -> list[dict]:
    """Retrieve most relevant chunks for a query within a deal."""
    client = await get_client()
    limit = limit or settings.MAX_CONTEXT_CHUNKS

    query_vector = (await orchestrator.embed([query]))[0]

    filters = [FieldCondition(key="deal_id", match=MatchValue(value=deal_id))]
    if document_ids:
        filters.append(FieldCondition(key="document_id", match=MatchValue(value=document_ids[0])))

    results = await client.search(
        collection_name=settings.QDRANT_COLLECTION,
        query_vector=query_vector,
        query_filter=Filter(must=filters),
        limit=limit,
        with_payload=True,
    )

    return [
        {
            "text": r.payload["text"],
            "score": r.score,
            "document_name": r.payload.get("document_name", ""),
            "document_type": r.payload.get("document_type", ""),
            "page": r.payload.get("page", 0),
            "document_id": r.payload.get("document_id", ""),
        }
        for r in results
    ]


async def delete_document_chunks(document_id: str):
    """Remove all chunks for a document (e.g. on re-upload)."""
    client = await get_client()
    await client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )
