"""Unified async LLM client supporting OpenAI, Anthropic, Gemini, DeepSeek, Groq, OpenRouter, Ollama."""

from __future__ import annotations

import json
import re
from typing import Any, Optional
import httpx

from vera.config import Settings


class AsyncLLMClient:
    """Async multi-provider LLM client with strict timeout and deterministic temperature=0."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(settings.llm_timeout_sec))

    @property
    def enabled(self) -> bool:
        prov = self.settings.llm_provider
        if prov == "deterministic":
            return False
        if prov == "ollama":
            return True
        return bool(self.settings.llm_api_key)

    async def close(self) -> None:
        await self._client.aclose()

    async def complete_json(self, system: str, user: str) -> Optional[dict[str, Any]]:
        if not self.enabled:
            return None
        try:
            raw = await self._call_provider(system, user)
            if not raw:
                return None
            return self._parse_json_object(raw)
        except Exception:
            return None

    async def _call_provider(self, system: str, user: str) -> str:
        prov = self.settings.llm_provider
        key = self.settings.llm_api_key
        model = self.settings.effective_model_name()

        if prov in ("openai", "deepseek", "groq", "openrouter"):
            base_urls = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "deepseek": "https://api.deepseek.com/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
            }
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
            if prov == "openrouter":
                headers["HTTP-Referer"] = "https://magicpin.com"
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": 600,
            }
            if prov in ("openai", "deepseek"):
                payload["response_format"] = {"type": "json_object"}
            resp = await self._client.post(base_urls[prov], json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

        if prov == "anthropic":
            resp = await self._client.post(
                "https://api.anthropic.com/v1/messages",
                json={
                    "model": model,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                    "temperature": 0.0,
                    "max_tokens": 600,
                },
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["content"][0]["text"]

        if prov == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            resp = await self._client.post(
                url,
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"parts": [{"text": user}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "maxOutputTokens": 2048,
                        "responseMimeType": "application/json",
                    },
                },
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

        if prov == "ollama":
            resp = await self._client.post(
                f"{self.settings.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": model,
                    "prompt": f"{system}\n\n{user}",
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")

        return ""

    @staticmethod
    def _parse_json_object(text: str) -> Optional[dict[str, Any]]:
        text = text.strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            obj = json.loads(match.group())
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
