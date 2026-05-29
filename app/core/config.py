"""
PEARSON configuration — environment-driven, model-agnostic
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):

    # --- API Keys (set via environment) ---
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    COHERE_API_KEY: str = ""

    # --- Vector Store ---
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "pearson_documents"

    # --- Database ---
    DATABASE_URL: str = "sqlite:///./pearson.db"

    # --- CORS ---
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "https://pearson.app"]

    # --- Model routing defaults ---
    # Task → preferred model. Overridable at runtime.
    MODEL_ROUTING: dict = {
        "extraction":   "gpt-4o",           # Structured data extraction from docs
        "reasoning":    "claude-sonnet-4-5", # Legal reasoning, conflict detection
        "drafting":     "claude-sonnet-4-5", # Summary generation
        "fast_chat":    "gpt-4o-mini",       # Low-latency Q&A
        "embeddings":   "text-embedding-3-large",
        "fallback":     "claude-sonnet-4-5",
    }

    # --- Processing ---
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    MAX_CONTEXT_CHUNKS: int = 12
    MAX_FILE_SIZE_MB: int = 50

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
