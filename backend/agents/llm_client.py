"""
Optional BYOK LLM Adapter (OpenAI / Gemini / DeepSeek) with strict Tool-First Grounding
and zero-downtime deterministic fallback.

API keys are read strictly from per-request headers (`X-LLM-Provider`, `X-LLM-Api-Key`, `X-LLM-Model`)
or server environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`),
never written to disk or logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional
import httpx


@dataclass(frozen=True)
class ResolvedLLMConfig:
    provider: Optional[str]  # 'openai' | 'gemini' | 'deepseek' | None
    api_key: Optional[str]
    model: Optional[str]

    @property
    def enabled(self) -> bool:
        return bool(self.provider and self.api_key)


DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "gemini": "gemini-2.0-flash",
}


def get_configured_llm_providers() -> Dict[str, bool]:
    """Reports which LLM providers have server-side env keys configured (booleans only, no secrets)."""
    return {
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "gemini": bool(os.getenv("GEMINI_API_KEY")),
        "deepseek": bool(os.getenv("DEEPSEEK_API_KEY")),
    }


def resolve_llm_config(
    requested_provider: Optional[str] = None,
    requested_model: Optional[str] = None,
    header_provider: Optional[str] = None,
    header_api_key: Optional[str] = None,
    header_model: Optional[str] = None,
) -> ResolvedLLMConfig:
    """Resolves active LLM config from request headers -> request body -> environment variables."""
    prov = (header_provider or requested_provider or "").strip().lower()
    if prov in ("", "none", "deterministic", "off"):
        # If header explicitly gave an API key without provider, infer openai
        if header_api_key:
            prov = "openai"
        else:
            # Check env auto-detect only if requested_provider wasn't explicitly 'none'
            if requested_provider and requested_provider.strip().lower() == "none":
                return ResolvedLLMConfig(None, None, None)
            for candidate, env_name in (
                ("deepseek", "DEEPSEEK_API_KEY"),
                ("openai", "OPENAI_API_KEY"),
                ("gemini", "GEMINI_API_KEY"),
            ):
                key = os.getenv(env_name)
                if key:
                    return ResolvedLLMConfig(candidate, key, header_model or requested_model or DEFAULT_MODELS[candidate])
            return ResolvedLLMConfig(None, None, None)

    env_map = {
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    if prov not in env_map:
        return ResolvedLLMConfig(None, None, None)

    api_key = (header_api_key or os.getenv(env_map[prov]) or "").strip()
    if not api_key:
        return ResolvedLLMConfig(None, None, None)

    model = (header_model or requested_model or DEFAULT_MODELS[prov]).strip()
    return ResolvedLLMConfig(prov, api_key, model)


async def generate_llm_prose(
    config: ResolvedLLMConfig,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: float = 8.0,
) -> Optional[str]:
    """
    Calls OpenAI / DeepSeek / Gemini REST APIs via httpx with strict timeout.
    Returns None on any failure so the caller cleanly falls back to deterministic quant narrative.
    """
    if not config.enabled or not config.provider or not config.api_key or not config.model:
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            if config.provider in ("openai", "deepseek"):
                base_url = (
                    "https://api.deepseek.com/v1/chat/completions"
                    if config.provider == "deepseek"
                    else "https://api.openai.com/v1/chat/completions"
                )
                resp = await client.post(
                    base_url,
                    headers={
                        "Authorization": f"Bearer {config.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": config.model,
                        "temperature": 0.35,
                        "max_tokens": 550,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return text.strip() or None

            if config.provider == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{config.model}:generateContent?key={config.api_key}"
                )
                resp = await client.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 550},
                    },
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    return None
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts)
                return text.strip() or None
    except Exception:
        return None

    return None
