"""Gemini agent using the google-genai SDK directly."""

from __future__ import annotations

import os

from google import genai
from google.genai import types

from src.agents.base import BaseAgent, InvokeResult


class GeminiAgent(BaseAgent):
    def __init__(self, name: str = "gemini", model: str = "gemini-3.1-pro-preview", **kwargs):
        super().__init__(name, model, **kwargs)
        self.client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        self.max_tokens = kwargs.get("max_tokens", 16000)
        self.thinking_level = kwargs.get("thinking_level", "MEDIUM")

    def invoke(self, system: str, content: str | list[dict]) -> InvokeResult:
        parts = self._format_content(content)

        config = types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_tokens,
            thinking_config=types.ThinkingConfig(
                thinking_budget=10000,
            ),
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=parts,
            config=config,
        )

        text = self._extract_text(response)
        usage = response.usage_metadata
        thinking_tokens = 0
        if usage and hasattr(usage, "thoughts_token_count"):
            thinking_tokens = usage.thoughts_token_count or 0

        return InvokeResult(
            text=text,
            input_tokens=usage.prompt_token_count if usage else 0,
            output_tokens=usage.candidates_token_count if usage else 0,
            thinking_tokens=thinking_tokens,
        )

    def _format_content(self, content: str | list[dict]) -> list:
        if isinstance(content, str):
            return [content]
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append(types.Part.from_text(text=part["text"]))
            elif part["type"] == "image":
                import base64
                parts.append(types.Part.from_bytes(
                    data=base64.b64decode(part["data"]),
                    mime_type=part["media_type"],
                ))
        return [types.Content(role="user", parts=parts)]

    @staticmethod
    def _extract_text(response) -> str:
        texts = []
        for part in response.candidates[0].content.parts:
            if hasattr(part, "text") and part.text:
                if not getattr(part, "thought", False):
                    texts.append(part.text)
        return "\n".join(texts)

    @classmethod
    def from_config(cls, cfg: dict) -> GeminiAgent:
        return cls(
            model=cfg.get("model", "gemini-3.1-pro-preview"),
            max_tokens=cfg.get("max_tokens", 16000),
            thinking_level=cfg.get("thinking_level", "MEDIUM"),
        )
