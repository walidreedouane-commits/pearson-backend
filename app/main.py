"""
PEARSON — Transaction Intelligence Platform
FastAPI backend with multi-model orchestration
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core.config import settings
from app.core.vector_store import init_vector_store
from app.api import documents, chat, analysis, deals


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_vector_store()
    yield


app = FastAPI(
    title="PEARSON Transaction Intelligence",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(deals.router, prefix="/api/deals", tags=["deals"])
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(analysis.router, prefix="/api/analysis", tags=["analysis"])


@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}
