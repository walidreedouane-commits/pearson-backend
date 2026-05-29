"""PEARSON — Deals API"""

import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

router = APIRouter()

_deals: dict[str, dict] = {}


class DealCreate(BaseModel):
    name: str
    deal_type: str = "unknown"  # LBO, trade_sale, capital_raise, etc.
    description: Optional[str] = None


class DealResponse(BaseModel):
    deal_id: str
    name: str
    deal_type: str
    created_at: str
    document_count: int = 0


@router.post("/", response_model=DealResponse)
async def create_deal(payload: DealCreate):
    deal_id = str(uuid.uuid4())
    deal = {
        "deal_id": deal_id,
        "name": payload.name,
        "deal_type": payload.deal_type,
        "description": payload.description,
        "created_at": datetime.utcnow().isoformat(),
        "document_count": 0,
    }
    _deals[deal_id] = deal
    return DealResponse(**deal)


@router.get("/", response_model=list[DealResponse])
async def list_deals():
    return [DealResponse(**d) for d in _deals.values()]


@router.get("/{deal_id}", response_model=DealResponse)
async def get_deal(deal_id: str):
    if deal_id not in _deals:
        raise HTTPException(404, "Deal not found")
    return DealResponse(**_deals[deal_id])


@router.delete("/{deal_id}")
async def delete_deal(deal_id: str):
    if deal_id not in _deals:
        raise HTTPException(404, "Deal not found")
    del _deals[deal_id]
    return {"status": "deleted"}
