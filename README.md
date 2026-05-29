# PEARSON — Transaction Intelligence Platform

## Architecture

```
┌─────────────────────────────────────────┐
│           PEARSON Frontend              │
│   Next.js 14 · TypeScript · Tailwind   │
└──────────────┬──────────────────────────┘
               │ REST API
┌──────────────▼──────────────────────────┐
│         FastAPI Backend                 │
│                                         │
│  ┌─────────────────────────────────┐   │
│  │     Orchestration Layer          │   │
│  │  LiteLLM — model-agnostic       │   │
│  │  Route by: task · cost · speed  │   │
│  └──────────┬──────────────────────┘   │
│             │                           │
│  ┌──────────▼──────────────────────┐   │
│  │   Legal Intelligence Layer       │   │
│  │  ├── RiskEngine                  │   │
│  │  ├── CrossDocAnalyzer            │   │
│  │  ├── TimelineGenerator           │   │
│  │  └── DealExtractor               │   │
│  └─────────────────────────────────┘   │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│           Data Layer                    │
│  Qdrant (semantic search)               │
│  PostgreSQL / SQLite (metadata)         │
└─────────────────────────────────────────┘
```

## Model Routing

PEARSON routes to different models based on task type.
No code changes required to switch providers.

| Task                | Default Model       | Fallback           |
|---------------------|---------------------|--------------------|
| extraction          | gpt-4o              | claude-sonnet-4-5  |
| reasoning / chat    | claude-sonnet-4-5   | gpt-4o             |
| conflict detection  | claude-sonnet-4-5   | gpt-4o             |
| fast Q&A            | gpt-4o-mini         | gemini-flash       |
| timeline            | gpt-4o              | claude-sonnet-4-5  |
| embeddings          | text-embedding-3-large | —               |

## Setup

### 1. Backend

```bash
cd pearson
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Fill in your API keys

# Start Qdrant (vector store) locally
docker run -p 6333:6333 qdrant/qdrant

# Start PEARSON API
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### 2. Frontend

The frontend is a standalone HTML artifact.
For Next.js production deployment:

```bash
npx create-next-app@latest pearson-web --typescript --tailwind
# Connect to http://localhost:8000
```

## API Reference

### Deals
```
POST   /api/deals              Create a deal
GET    /api/deals              List all deals
GET    /api/deals/{id}         Get a deal
```

### Documents
```
POST   /api/documents/upload   Upload & index a document
GET    /api/documents/deal/{deal_id}  List deal documents
DELETE /api/documents/{id}     Remove a document
```

### Chat
```
POST   /api/chat               Ask a question with citations
DELETE /api/chat/history/{deal_id}  Clear conversation
```

### Analysis
```
POST   /api/analysis/risks     Risk engine
POST   /api/analysis/conflicts Cross-document conflicts
POST   /api/analysis/timeline  Timeline generation
POST   /api/analysis/extract   Deal parameter extraction
POST   /api/analysis/full      Run all analyses
```

## Example Workflow

```python
import httpx

BASE = "http://localhost:8000"

# 1. Create a deal
deal = httpx.post(f"{BASE}/api/deals", json={"name": "Project Falcon", "deal_type": "LBO"}).json()
deal_id = deal["deal_id"]

# 2. Upload documents
with open("spa.pdf", "rb") as f:
    doc = httpx.post(f"{BASE}/api/documents/upload",
        data={"deal_id": deal_id},
        files={"file": f}
    ).json()

# 3. Run full analysis
analysis = httpx.post(f"{BASE}/api/analysis/full", json={"deal_id": deal_id}).json()

# 4. Chat
answer = httpx.post(f"{BASE}/api/chat", json={
    "deal_id": deal_id,
    "question": "What is the indemnification cap and is it market standard?"
}).json()
print(answer["answer"])
print(answer["citations"])
```

## Scaling Roadmap

### Phase 1 — MVP (current)
- Document upload + semantic indexing
- AI-powered deal chat with citations
- Risk engine
- Cross-document conflict detection
- Timeline generation

### Phase 2 — Intelligence
- Market intelligence database (comparable deals)
- W&I insurance benchmarking
- Clause-level comparison
- Export to PDF/Word

### Phase 3 — Platform
- Multi-user workspaces
- Deal collaboration
- Legal database integrations (Westlaw, Practical Law)
- Audit trail for all AI outputs
- Custom model fine-tuning on legal data

## The Moat

The models (Claude, GPT-4, Gemini) are commodities.

PEARSON's value comes from:
1. **Legal intelligence layer** — domain-specific prompts, workflows, evaluation
2. **Cross-document reasoning** — connecting facts across hundreds of pages
3. **Transaction data** — proprietary deal benchmarks built over time
4. **Trust infrastructure** — every output is cited, auditable, explainable
5. **User experience** — designed for senior professionals, not developers
