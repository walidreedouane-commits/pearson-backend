"""
PEARSON — Chat API
Document Q&A with source citations and model routing.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.services.chat_service import chat

router = APIRouter()

# Per-deal conversation history (replace with DB in production)
_conversations: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    deal_id: str
    question: str
    document_ids: Optional[list[str]] = None
    reset_history: bool = False


class Citation(BaseModel):
    ref: str
    document_name: str
    document_type: str
    page: int
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    model_used: str
    task_type: str
    chunks_used: int


@router.post("/", response_model=ChatResponse)
async def ask(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    if request.reset_history and request.deal_id in _conversations:
        del _conversations[request.deal_id]

    history = _conversations.get(request.deal_id, [])

    result = await chat(
        question=request.question,
        deal_id=request.deal_id,
        conversation_history=history,
        document_ids=request.document_ids,
    )

    # Update history
    if request.deal_id not in _conversations:
        _conversations[request.deal_id] = []

    _conversations[request.deal_id].extend([
        {"role": "user", "content": request.question},
        {"role": "assistant", "content": result["answer"]},
    ])

    # Keep last 20 turns
    _conversations[request.deal_id] = _conversations[request.deal_id][-20:]

    return ChatResponse(
        answer=result["answer"],
        citations=[Citation(**c) for c in result["citations"]],
        model_used=result["model_used"],
        task_type=result["task_type"],
        chunks_used=result["chunks_used"],
    )


@router.delete("/history/{deal_id}")
async def clear_history(deal_id: str):
    if deal_id in _conversations:
        del _conversations[deal_id]
    return {"status": "cleared"}
