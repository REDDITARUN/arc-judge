"""Base agent interface — no LangChain, plain Python."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class InvokeResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


class BaseAgent(abc.ABC):
    """Every agent implements invoke(system, content) -> InvokeResult.

    Content uses a unified format:
      [{"type": "text", "text": "..."}, {"type": "image", "data": "<b64>", "media_type": "image/png"}, ...]
    Each subclass converts to its SDK's native format.
    """

    def __init__(self, name: str, model: str, **kwargs: Any) -> None:
        self.name = name
        self.model = model
        self.extra = kwargs

    @abc.abstractmethod
    def invoke(self, system: str, content: str | list[dict]) -> InvokeResult:
        """Call the model. system = system prompt, content = user message parts."""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r} model={self.model!r}>"
