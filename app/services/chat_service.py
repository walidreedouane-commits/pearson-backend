"""
PEARSON Deal Chat Service
Cited, source-grounded Q&A over transaction documents.
Every answer is traced back to specific document sections.
"""

import logging
from typing import Optional, AsyncGenerator

from app.core.orchestrator import orchestrator
from app.core.vector_store import semantic_search

logger = logging.getLogger(__name__)


CHAT_SYSTEM_PROMPT = """You are PEARSON, a transaction intelligence system used by M&A lawyers, private equity analysts, and investment bankers.

You answer questions about transaction documents with precision and authority.

RULES:
1. Answer ONLY from the provided document excerpts. Never hallucinate.
2. Every substantive claim MUST be cited using [Doc: {document_name} · p.{page}] format.
3. If the information is not in the provided excerpts, say: "This information is not in the indexed documents."
4. Be direct and precise — your users are senior professionals. No filler, no hedging without reason.
5. When relevant, flag risks, market standard deviations, or issues requiring attention.
6. Structure longer answers with clear sections when the question warrants it.

You are not a chatbot. You are transaction intelligence."""


MARKET_INTELLIGENCE_CONTEXT = """
Market standard ranges for M&A transactions (Western Europe / UK, 2022–2024):
- Indemnification cap: 10–30% of consideration (W&I insured: 15–25%)
- De minimis threshold: 0.1–0.3% of consideration
- Basket/deductible: 0.5–1% of consideration
- Warranty period: 18–24 months general, 7 years tax
- Earn-out periods: 12–36 months typically
- MAC clauses: highly negotiated; 6–12 month measurement periods common
- Governing law: English law most common in cross-border European M&A
"""


async def chat(
    question: str,
    deal_id: str,
    conversation_history: list[dict],
    document_ids: Optional[list[str]] = None,
    include_market_context: bool = True,
) -> dict:
    """
    Answer a question about a deal using RAG + multi-model orchestration.
    Returns answer with citations and model metadata.
    """
    # Retrieve relevant chunks
    chunks = await semantic_search(
        query=question,
        deal_id=deal_id,
        limit=10,
        document_ids=document_ids,
    )

    if not chunks:
        return {
            "answer": "No relevant document excerpts found for this question. Please ensure documents have been uploaded and indexed.",
            "citations": [],
            "model_used": "none",
            "chunks_used": 0,
        }

    # Format context with citation markers
    context_parts = []
    citations = []
    for i, chunk in enumerate(chunks):
        ref = f"[{chunk['document_name']} · p.{chunk['page']}]"
        context_parts.append(f"{ref}\n{chunk['text']}")
        citations.append({
            "ref": ref,
            "document_name": chunk["document_name"],
            "document_type": chunk["document_type"],
            "page": chunk["page"],
            "relevance_score": round(chunk["score"], 3),
        })

    context = "\n\n---\n\n".join(context_parts)

    if include_market_context:
        context += f"\n\n---\nMARKET INTELLIGENCE:\n{MARKET_INTELLIGENCE_CONTEXT}"

    # Determine task type based on question
    task_type = _classify_question(question)

    # Build messages with conversation history
    messages = []
    for turn in conversation_history[-6:]:  # Keep last 3 exchanges
        messages.append(turn)

    messages.append({
        "role": "user",
        "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION: {question}"
    })

    response = await orchestrator.complete(
        messages=messages,
        task_type=task_type,
        system=CHAT_SYSTEM_PROMPT,
        temperature=0.15,
        max_tokens=2000,
    )

    return {
        "answer": response.content,
        "citations": citations[:5],  # Return top 5 most relevant sources
        "model_used": response.model_used,
        "task_type": task_type,
        "chunks_used": len(chunks),
        "tokens": {
            "in": response.tokens_in,
            "out": response.tokens_out,
        }
    }


def _classify_question(question: str) -> str:
    """Route the question to the appropriate model task type."""
    q = question.lower()

    reasoning_keywords = [
        "risk", "conflict", "contradiction", "inconsistency", "analyse", "analyze",
        "implications", "what does this mean", "should we", "is this market",
        "compare", "assess", "evaluate"
    ]
    fast_keywords = [
        "what is", "who is", "when is", "how much", "what date",
        "define", "list", "show me"
    ]

    if any(kw in q for kw in reasoning_keywords):
        return "reasoning"
    if any(kw in q for kw in fast_keywords):
        return "fast_chat"
    return "reasoning"  # Default to reasoning for legal Q&A
