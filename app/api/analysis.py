"""
PEARSON — Analysis API
Risk engine, cross-document conflict detection, timeline, deal extraction.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.intelligence.legal_intelligence import (
    risk_engine, cross_doc_analyzer, timeline_generator, deal_extractor
)

router = APIRouter()


class AnalysisRequest(BaseModel):
    deal_id: str


# --- Risk Engine ---

@router.post("/risks")
async def analyze_risks(request: AnalysisRequest):
    """Run the risk intelligence engine on all deal documents."""
    try:
        result = await risk_engine.analyze(request.deal_id)
        return result
    except Exception as e:
        raise HTTPException(500, f"Risk analysis failed: {str(e)}")


# --- Cross-Document Analysis ---

@router.post("/conflicts")
async def detect_conflicts(request: AnalysisRequest):
    """Detect cross-document contradictions and disclosure gaps."""
    try:
        result = await cross_doc_analyzer.analyze(request.deal_id)
        return result
    except Exception as e:
        raise HTTPException(500, f"Conflict detection failed: {str(e)}")


# --- Timeline Generation ---

@router.post("/timeline")
async def generate_timeline(request: AnalysisRequest):
    """Reconstruct the transaction timeline from indexed documents."""
    try:
        result = await timeline_generator.generate(request.deal_id)
        return result
    except Exception as e:
        raise HTTPException(500, f"Timeline generation failed: {str(e)}")


# --- Deal Extraction ---

@router.post("/extract")
async def extract_deal_parameters(request: AnalysisRequest):
    """Extract structured deal parameters (parties, economics, key terms)."""
    try:
        result = await deal_extractor.extract(request.deal_id)
        return result
    except Exception as e:
        raise HTTPException(500, f"Deal extraction failed: {str(e)}")


# --- Full Analysis (runs all four in sequence) ---

@router.post("/full")
async def full_analysis(request: AnalysisRequest):
    """Run complete PEARSON analysis: extraction + risks + conflicts + timeline."""
    results = {}

    try:
        results["deal_parameters"] = await deal_extractor.extract(request.deal_id)
    except Exception as e:
        results["deal_parameters"] = {"error": str(e)}

    try:
        results["risks"] = await risk_engine.analyze(request.deal_id)
    except Exception as e:
        results["risks"] = {"error": str(e)}

    try:
        results["conflicts"] = await cross_doc_analyzer.analyze(request.deal_id)
    except Exception as e:
        results["conflicts"] = {"error": str(e)}

    try:
        results["timeline"] = await timeline_generator.generate(request.deal_id)
    except Exception as e:
        results["timeline"] = {"error": str(e)}

    return results
