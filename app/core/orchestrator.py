"""
PEARSON Orchestration Layer
Harvey-style multi-model routing — one interface, multiple providers behind.

The user never knows which model answered.
The system routes based on: task type, cost, latency, and quality requirements.
"""

import os
import time
import logging
from typing import AsyncGenerator, Optional, Any
from dataclasses import dataclass

import litellm
from litellm import acompletion, aembedding

from app.core.config import settings

logger = logging.getLogger(__name__)

# Wire up LiteLLM with all provider keys
os.environ["ANTHROPIC_API_KEY"] = settings.ANTHROPIC_API_KEY
os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
os.environ["GOOGLE_API_KEY"] = settings.GOOGLE_API_KEY

litellm.drop_params = True  # Ignore unsupported params per model


@dataclass
class ModelResponse:
    content: str
    model_used: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    task_type: str


@dataclass
class RoutingDecision:
    model: str
    reason: str
    task_type: str


class PearsonOrchestrator:
    """
    Central orchestration layer for PEARSON.
    Routes requests to the optimal model based on task type.
    All callers interact with this class — never with a model directly.
    """

    # Model registry — add new providers here without touching business logic
    MODEL_REGISTRY = {
        # Anthropic
        "claude-sonnet-4-5":    {"provider": "anthropic", "context_window": 200_000, "cost_per_1k_in": 0.003},
        "claude-opus-4-5":      {"provider": "anthropic", "context_window": 200_000, "cost_per_1k_in": 0.015},
        # OpenAI
        "gpt-4o":               {"provider": "openai", "context_window": 128_000, "cost_per_1k_in": 0.005},
        "gpt-4o-mini":          {"provider": "openai", "context_window": 128_000, "cost_per_1k_in": 0.00015},
        "o1-mini":              {"provider": "openai", "context_window": 128_000, "cost_per_1k_in": 0.003},
        # Google
        "gemini/gemini-2.0-flash": {"provider": "google", "context_window": 1_000_000, "cost_per_1k_in": 0.0001},
    }

    # Task routing table
    # Priority: quality → cost → latency (tunable per task)
    TASK_ROUTING = {
        "extraction":       ["gpt-4o", "claude-sonnet-4-5"],
        "reasoning":        ["claude-sonnet-4-5", "gpt-4o"],
        "conflict_detect":  ["claude-sonnet-4-5", "gpt-4o"],
        "risk_analysis":    ["claude-sonnet-4-5", "gpt-4o"],
        "drafting":         ["claude-sonnet-4-5", "gpt-4o"],
        "fast_chat":        ["gpt-4o-mini", "gemini/gemini-2.0-flash"],
        "timeline":         ["gpt-4o", "claude-sonnet-4-5"],
        "market_compare":   ["claude-sonnet-4-5", "gpt-4o"],
        "fallback":         ["claude-sonnet-4-5"],
    }

    def route(self, task_type: str, force_model: Optional[str] = None) -> RoutingDecision:
        """Determine which model to use for a given task."""
        if force_model and force_model in self.MODEL_REGISTRY:
            return RoutingDecision(
                model=force_model,
                reason="forced by caller",
                task_type=task_type,
            )

        candidates = self.TASK_ROUTING.get(task_type, self.TASK_ROUTING["fallback"])

        # Simple availability check — in production, add circuit breakers here
        for model in candidates:
            meta = self.MODEL_REGISTRY.get(model, {})
            provider = meta.get("provider", "")
            if self._provider_available(provider):
                return RoutingDecision(model=model, reason=f"routing rule for {task_type}", task_type=task_type)

        # Hard fallback
        return RoutingDecision(model="claude-sonnet-4-5", reason="hard fallback", task_type=task_type)

    def _provider_available(self, provider: str) -> bool:
        key_map = {
            "anthropic": settings.ANTHROPIC_API_KEY,
            "openai": settings.OPENAI_API_KEY,
            "google": settings.GOOGLE_API_KEY,
        }
        return bool(key_map.get(provider, ""))

    async def complete(
        self,
        messages: list[dict],
        task_type: str = "fallback",
        force_model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> ModelResponse:
        """
        Single entry point for all LLM completions.
        Returns a ModelResponse with metadata — model used is always tracked.
        """
        decision = self.route(task_type, force_model)
        model = decision.model

        if system:
            messages = [{"role": "system", "content": system}] + messages

        start = time.monotonic()

        try:
            response = await acompletion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            content = response.choices[0].message.content
            usage = response.usage

            return ModelResponse(
                content=content,
                model_used=model,
                tokens_in=usage.prompt_tokens,
                tokens_out=usage.completion_tokens,
                latency_ms=(time.monotonic() - start) * 1000,
                task_type=task_type,
            )

        except Exception as e:
            logger.error(f"Model {model} failed for task {task_type}: {e}")

            # Try next model in routing table
            candidates = self.TASK_ROUTING.get(task_type, [])
            for fallback_model in candidates:
                if fallback_model != model:
                    logger.info(f"Falling back to {fallback_model}")
                    try:
                        response = await acompletion(
                            model=fallback_model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        content = response.choices[0].message.content
                        usage = response.usage
                        return ModelResponse(
                            content=content,
                            model_used=fallback_model,
                            tokens_in=usage.prompt_tokens,
                            tokens_out=usage.completion_tokens,
                            latency_ms=(time.monotonic() - start) * 1000,
                            task_type=task_type,
                        )
                    except Exception:
                        continue

            raise RuntimeError(f"All models failed for task {task_type}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings — always uses the configured embedding model."""
        response = await aembedding(
            model=f"openai/{settings.MODEL_ROUTING['embeddings']}",
            input=texts,
        )
        return [item["embedding"] for item in response.data]


# Singleton — import this everywhere
orchestrator = PearsonOrchestrator()
