"""
PEARSON Legal Intelligence Layer
This is the moat.

Three engines:
1. RiskEngine — detects transaction risks from document chunks
2. CrossDocAnalyzer — finds contradictions and conflicts across documents
3. TimelineGenerator — reconstructs deal chronology from documents

All use the orchestrator for model-agnostic LLM calls.
"""

import json
import re
import logging
from typing import Optional

from app.core.orchestrator import orchestrator
from app.core.vector_store import semantic_search

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SYSTEM PROMPTS — the legal intelligence lives here
# ---------------------------------------------------------------------------

RISK_SYSTEM_PROMPT = """You are a senior M&A transaction analyst with expertise in deal risk identification.

You will receive document excerpts from a transaction data room. Your task is to identify ALL material transaction risks.

For each risk, output valid JSON in this exact format:
{
  "risks": [
    {
      "title": "short title",
      "description": "detailed explanation referencing the specific clause or section",
      "severity": "critical" | "high" | "medium" | "low",
      "category": "legal" | "financial" | "regulatory" | "operational" | "tax" | "contractual",
      "source_document": "document name or section reference",
      "recommendation": "actionable next step for the deal team"
    }
  ]
}

Be precise. Only identify real risks — do not hallucinate. If a risk is speculative, flag it as low severity.
Respond ONLY with the JSON object, no preamble or explanation."""


CONFLICT_SYSTEM_PROMPT = """You are a cross-document legal analyst specializing in due diligence for M&A transactions.

You will receive pairs of document excerpts. Your task is to identify CONTRADICTIONS, INCONSISTENCIES, and DISCLOSURE GAPS between them.

A conflict exists when:
- Document A asserts X, Document B asserts not-X or contradicts X
- Document A warrants no issue exists, Document B identifies that issue
- Figures, dates, or facts differ materially between documents

Output valid JSON:
{
  "conflicts": [
    {
      "title": "short description of the conflict",
      "type": "contradiction" | "disclosure_gap" | "numerical_discrepancy" | "factual_inconsistency",
      "severity": "critical" | "high" | "medium" | "low",
      "document_a": {"name": "...", "section": "...", "text": "..."},
      "document_b": {"name": "...", "section": "...", "text": "..."},
      "explanation": "why this conflict is material and what it means for the transaction",
      "confidence": 0.0-1.0
    }
  ]
}

Only flag genuine conflicts. A confidence score below 0.7 means uncertain — still include but flag.
Respond ONLY with the JSON object."""


TIMELINE_SYSTEM_PROMPT = """You are a transaction lawyer reconstructing the chronological structure of a deal.

From the document excerpts provided, extract ALL temporal milestones and construct a transaction timeline.

Output valid JSON:
{
  "timeline": [
    {
      "event": "event name",
      "date": "specific date, period (Q1 2025), or relative description",
      "status": "completed" | "in_progress" | "pending" | "expired",
      "description": "details from the documents",
      "source_document": "document and section reference",
      "is_critical_path": true | false
    }
  ],
  "deal_structure": {
    "type": "LBO" | "trade_sale" | "merger" | "capital_raise" | "refinancing" | "restructuring" | "unknown",
    "signing_date": "...",
    "expected_closing": "...",
    "total_duration_weeks": estimated number or null
  }
}

Order events chronologically. Respond ONLY with the JSON object."""


EXTRACTION_SYSTEM_PROMPT = """You are a legal data extraction specialist for M&A transactions.

Extract structured deal parameters from the provided document excerpts.

Output valid JSON:
{
  "parties": {
    "acquirer": "...",
    "vendor": "...",
    "target": "...",
    "lenders": [...],
    "legal_advisors": {"buy_side": "...", "sell_side": "..."},
    "financial_advisors": {"buy_side": "...", "sell_side": "..."}
  },
  "economics": {
    "enterprise_value": "...",
    "equity_value": "...",
    "purchase_price": "...",
    "net_debt": "...",
    "ebitda_multiple": "...",
    "earn_out": "...",
    "currency": "..."
  },
  "key_terms": {
    "indemnification_cap": "...",
    "warranty_period": "...",
    "governing_law": "...",
    "dispute_resolution": "..."
  }
}

Use null for fields not found in the documents. Never invent values.
Respond ONLY with the JSON object."""


# ---------------------------------------------------------------------------
# RISK ENGINE
# ---------------------------------------------------------------------------

class RiskEngine:
    """Detects transaction risks from indexed document chunks."""

    RISK_QUERIES = [
        "litigation proceedings legal disputes arbitration",
        "change of control consent required third party",
        "tax assessment audit proceeding DGFiP HMRC IRS",
        "covenant breach leverage ratio financial maintenance",
        "key man dependency management retention",
        "regulatory approval antitrust clearance",
        "material adverse change MAC clause",
        "environmental liability contamination",
        "pension deficit unfunded liability",
        "customer concentration revenue dependency",
        "intellectual property ownership dispute",
        "employment dispute unfair dismissal collective",
    ]

    async def analyze(self, deal_id: str) -> dict:
        """
        Run risk analysis across all deal documents.
        Uses multiple targeted queries to surface relevant chunks.
        """
        all_chunks = []

        for query in self.RISK_QUERIES:
            chunks = await semantic_search(query, deal_id, limit=4)
            all_chunks.extend(chunks)

        # Deduplicate by text
        seen = set()
        unique_chunks = []
        for chunk in all_chunks:
            if chunk["text"] not in seen:
                seen.add(chunk["text"])
                unique_chunks.append(chunk)

        if not unique_chunks:
            return {"risks": []}

        context = self._format_chunks(unique_chunks)

        response = await orchestrator.complete(
            messages=[{
                "role": "user",
                "content": f"Analyze these transaction document excerpts for risks:\n\n{context}"
            }],
            task_type="risk_analysis",
            system=RISK_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=3000,
        )

        return self._parse_json(response.content, "risks", response.model_used)

    def _format_chunks(self, chunks: list[dict]) -> str:
        parts = []
        for c in chunks:
            parts.append(
                f"[{c['document_name']} · p.{c['page']}]\n{c['text']}"
            )
        return "\n\n---\n\n".join(parts)

    def _parse_json(self, content: str, key: str, model: str) -> dict:
        try:
            clean = re.sub(r"```json|```", "", content).strip()
            data = json.loads(clean)
            data["_model_used"] = model
            return data
        except Exception as e:
            logger.error(f"Failed to parse JSON from {model}: {e}\nContent: {content[:500]}")
            return {key: [], "_model_used": model, "_parse_error": str(e)}


# ---------------------------------------------------------------------------
# CROSS-DOCUMENT ANALYZER
# ---------------------------------------------------------------------------

class CrossDocAnalyzer:
    """
    Detects conflicts between document pairs.
    This is PEARSON's core differentiator.
    """

    # High-value conflict query pairs (document_a_query, document_b_query)
    CONFLICT_QUERIES = [
        ("no litigation no legal proceedings no disputes", "litigation proceedings tax audit regulatory"),
        ("representations warranties financial statements", "financial statements EBITDA adjustments qualifications"),
        ("no material adverse change MAC", "material adverse effect business condition"),
        ("intellectual property owned by target", "intellectual property licence third party"),
        ("employment contracts no claims", "employment disputes redundancy settlement"),
    ]

    async def analyze(self, deal_id: str) -> dict:
        all_conflicts = []

        for query_a, query_b in self.CONFLICT_QUERIES:
            chunks_a = await semantic_search(query_a, deal_id, limit=3)
            chunks_b = await semantic_search(query_b, deal_id, limit=3)

            if not chunks_a or not chunks_b:
                continue

            # Filter to chunks from DIFFERENT documents (cross-document only)
            doc_names_a = {c["document_name"] for c in chunks_a}
            chunks_b_filtered = [c for c in chunks_b if c["document_name"] not in doc_names_a]

            if not chunks_b_filtered:
                continue

            context = (
                "GROUP A (representations/warranties):\n"
                + self._format_chunks(chunks_a)
                + "\n\nGROUP B (factual findings/due diligence):\n"
                + self._format_chunks(chunks_b_filtered)
            )

            response = await orchestrator.complete(
                messages=[{
                    "role": "user",
                    "content": f"Find conflicts between these document groups:\n\n{context}"
                }],
                task_type="conflict_detect",
                system=CONFLICT_SYSTEM_PROMPT,
                temperature=0.05,
                max_tokens=2000,
            )

            result = self._parse_json(response.content)
            conflicts = result.get("conflicts", [])

            # Only keep high-confidence conflicts
            for conflict in conflicts:
                if conflict.get("confidence", 0) >= 0.65:
                    conflict["_model_used"] = response.model_used
                    all_conflicts.append(conflict)

        return {
            "conflicts": all_conflicts,
            "total_detected": len(all_conflicts),
        }

    def _format_chunks(self, chunks: list[dict]) -> str:
        return "\n\n".join(
            f"[{c['document_name']} · p.{c['page']}]\n{c['text']}"
            for c in chunks
        )

    def _parse_json(self, content: str) -> dict:
        try:
            clean = re.sub(r"```json|```", "", content).strip()
            return json.loads(clean)
        except Exception as e:
            logger.error(f"CrossDoc JSON parse error: {e}")
            return {"conflicts": []}


# ---------------------------------------------------------------------------
# TIMELINE GENERATOR
# ---------------------------------------------------------------------------

class TimelineGenerator:
    """Reconstructs the transaction chronology from document text."""

    TIMELINE_QUERIES = [
        "signing date execution agreement effective date",
        "conditions precedent satisfaction closing conditions",
        "regulatory approval antitrust clearance",
        "closing completion date target date",
        "earn-out period performance period measurement",
        "warranty period limitation claims expiry",
        "longstop date termination right backstop",
    ]

    async def generate(self, deal_id: str) -> dict:
        all_chunks = []
        for query in self.TIMELINE_QUERIES:
            chunks = await semantic_search(query, deal_id, limit=4)
            all_chunks.extend(chunks)

        # Deduplicate
        seen = set()
        unique = []
        for c in all_chunks:
            if c["text"] not in seen:
                seen.add(c["text"])
                unique.append(c)

        if not unique:
            return {"timeline": [], "deal_structure": {}}

        context = "\n\n---\n\n".join(
            f"[{c['document_name']} · p.{c['page']}]\n{c['text']}"
            for c in unique[:20]
        )

        response = await orchestrator.complete(
            messages=[{
                "role": "user",
                "content": f"Extract the transaction timeline from these documents:\n\n{context}"
            }],
            task_type="timeline",
            system=TIMELINE_SYSTEM_PROMPT,
            temperature=0.05,
            max_tokens=2500,
        )

        try:
            clean = re.sub(r"```json|```", "", response.content).strip()
            result = json.loads(clean)
            result["_model_used"] = response.model_used
            return result
        except Exception as e:
            logger.error(f"Timeline JSON parse error: {e}")
            return {"timeline": [], "deal_structure": {}, "_model_used": response.model_used}


# ---------------------------------------------------------------------------
# DEAL EXTRACTOR
# ---------------------------------------------------------------------------

class DealExtractor:
    """Extracts structured deal parameters (parties, economics, key terms)."""

    async def extract(self, deal_id: str) -> dict:
        queries = [
            "enterprise value equity value purchase price consideration",
            "acquirer purchaser buyer target company seller vendor",
            "indemnification cap warranty period governing law",
        ]

        all_chunks = []
        for query in queries:
            chunks = await semantic_search(query, deal_id, limit=5)
            all_chunks.extend(chunks)

        seen = set()
        unique = [c for c in all_chunks if c["text"] not in seen and not seen.add(c["text"])]

        context = "\n\n".join(
            f"[{c['document_name']}]\n{c['text']}" for c in unique[:15]
        )

        response = await orchestrator.complete(
            messages=[{
                "role": "user",
                "content": f"Extract deal parameters from:\n\n{context}"
            }],
            task_type="extraction",
            system=EXTRACTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1500,
        )

        try:
            clean = re.sub(r"```json|```", "", response.content).strip()
            result = json.loads(clean)
            result["_model_used"] = response.model_used
            return result
        except Exception as e:
            logger.error(f"Extraction JSON parse error: {e}")
            return {"_model_used": response.model_used, "_error": str(e)}


# Module-level singletons
risk_engine = RiskEngine()
cross_doc_analyzer = CrossDocAnalyzer()
timeline_generator = TimelineGenerator()
deal_extractor = DealExtractor()
