"""
Unified LLM client supporting Gemini, OpenAI, Anthropic, and DeepSeek.
All calls use temperature=0 for deterministic output.
"""

import json
import os
import httpx
from typing import Optional

TIMEOUT = 28  # leave 2s buffer for the 30s judge deadline


class LLMClient:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "")
        self._http = httpx.Client(timeout=TIMEOUT)

        if not self.api_key:
            raise ValueError("LLM_API_KEY not set")

        # Defaults per provider
        if not self.model:
            self.model = {
                "gemini": "gemini-2.0-flash",
                "openai": "gpt-4o-mini",
                "anthropic": "claude-3-5-sonnet-20241022",
                "deepseek": "deepseek-chat",
            }.get(self.provider, "gemini-2.0-flash")

    def complete(self, prompt: str, system: Optional[str] = None, max_tokens: int = 2000) -> str:
        """Call the configured LLM and return the text response."""
        dispatch = {
            "gemini": self._gemini,
            "openai": self._openai,
            "anthropic": self._anthropic,
            "deepseek": self._deepseek,
        }
        fn = dispatch.get(self.provider)
        if not fn:
            raise ValueError(f"Unknown provider: {self.provider}")
        return fn(prompt, system, max_tokens)

    # ── Gemini ────────────────────────────────────────────────────────────
    def _gemini(self, prompt: str, system: Optional[str], max_tokens: int) -> str:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
        }
        for attempt in range(3):
            resp = self._http.post(url, json=body)
            if resp.status_code == 429 and attempt < 2:
                import time
                time.sleep(2)
                continue
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]

    # ── OpenAI ────────────────────────────────────────────────────────────
    def _openai(self, prompt: str, system: Optional[str], max_tokens: int) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = self._http.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    # ── Anthropic ─────────────────────────────────────────────────────────
    def _anthropic(self, prompt: str, system: Optional[str], max_tokens: int) -> str:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        resp = self._http.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            json=body,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    # ── DeepSeek ──────────────────────────────────────────────────────────
    def _deepseek(self, prompt: str, system: Optional[str], max_tokens: int) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = self._http.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
