"""Claude agent using the Anthropic SDK directly (streaming to handle long requests)."""

from __future__ import annotations

import anthropic

from src.agents.base import BaseAgent, InvokeResult


class ClaudeAgent(BaseAgent):
    def __init__(self, name: str = "claude", model: str = "claude-opus-4-6", **kwargs):
        super().__init__(name, model, **kwargs)
        self.client = anthropic.Anthropic()
        self.max_tokens = kwargs.get("max_tokens", 16000)

    def invoke(self, system: str, content: str | list[dict]) -> InvokeResult:
        messages = [{"role": "user", "content": self._format_content(content)}]

        # Stream to avoid the 10-min non-streaming timeout on extended thinking
        text_blocks: list[str] = []
        thinking_text = ""
        input_tokens = 0
        output_tokens = 0

        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            thinking={"type": "adaptive"},
            system=system,
            messages=messages,
        ) as stream:
            response = stream.get_final_message()

        for block in response.content:
            if block.type == "text":
                text_blocks.append(block.text)
            elif block.type == "thinking":
                thinking_text += block.thinking

        usage = response.usage
        return InvokeResult(
            text="\n".join(text_blocks),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            thinking_tokens=len(thinking_text),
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
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": part["media_type"],
                        "data": part["data"],
                    },
                })
        return parts

    @classmethod
    def from_config(cls, cfg: dict) -> ClaudeAgent:
        return cls(
            model=cfg.get("model", "claude-opus-4-6"),
            max_tokens=cfg.get("max_tokens", 16000),
        )
