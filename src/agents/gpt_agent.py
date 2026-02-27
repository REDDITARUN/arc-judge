"""GPT agent using the OpenAI SDK directly."""

from __future__ import annotations

from openai import OpenAI

from src.agents.base import BaseAgent, InvokeResult


class GPTAgent(BaseAgent):
    def __init__(self, name: str = "gpt", model: str = "gpt-5.1", **kwargs):
        super().__init__(name, model, **kwargs)
        self.client = OpenAI()
        self.max_tokens = kwargs.get("max_tokens", 16000)
        self.reasoning_effort = kwargs.get("reasoning_effort", "medium")

    def invoke(self, system: str, content: str | list[dict]) -> InvokeResult:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": self._format_content(content)},
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_completion_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )

        choice = response.choices[0]
        text = choice.message.content or ""
        usage = response.usage

        reasoning_tokens = 0
        if usage and hasattr(usage, "completion_tokens_details"):
            details = usage.completion_tokens_details
            if details and hasattr(details, "reasoning_tokens"):
                reasoning_tokens = details.reasoning_tokens or 0

        return InvokeResult(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            thinking_tokens=reasoning_tokens,
        )

    def _format_content(self, content: str | list[dict]) -> str | list[dict]:
        if isinstance(content, str):
            return content
        parts = []
        for part in content:
            if part["type"] == "text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{part['media_type']};base64,{part['data']}"
                    },
                })
        return parts

    @classmethod
    def from_config(cls, cfg: dict) -> GPTAgent:
        return cls(
            model=cfg.get("model", "gpt-5.1"),
            max_tokens=cfg.get("max_tokens", 16000),
            reasoning_effort=cfg.get("reasoning_effort", "medium"),
        )
