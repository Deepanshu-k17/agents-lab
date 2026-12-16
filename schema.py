from dataclasses import dataclass, field
import json
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""
    # Opaque bytes attached by Gemini 3+ thinking models to functionCall parts.
    # Preserving this prevents 400 INVALID_ARGUMENT errors on multi-turn tool loops.
    thought_signature: bytes | None = None


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None
    tool_call_id: str | None = None

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role="user", content=content)

    @classmethod
    def assistant(
        cls,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
    ) -> "Message":
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, call: ToolCall, result: Any) -> "Message":
        serialized = result if isinstance(result, str) else json.dumps(result, default=str)
        return cls(
            role="tool",
            content=serialized,
            tool_name=call.name,
            tool_call_id=call.id,
        )


@dataclass
class LLMResponse:
    message: Message
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.message.content

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls

    @property
    def has_tool_calls(self) -> bool:
        return len(self.message.tool_calls) > 0