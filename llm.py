from collections.abc import Callable
import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
import ollama

from schema import LLMResponse, Message, ToolCall

load_dotenv()

# One-line provider switch (overridden by LLM_PROVIDER in .env if set):
# Valid values: "gemini" | "ollama"
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.8-flash",
    "ollama": "qwen3:4b",
}


def llm(
    messages: list[Message],
    tools: list[Callable[..., Any]] | None = None,
) -> LLMResponse:
    """Send normalized messages and optional Python tool functions to the configured LLM."""
    provider = os.getenv("LLM_PROVIDER", PROVIDER).strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. Expected 'gemini' or 'ollama'."
        )

    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]

    if provider == "gemini":
        return _call_gemini(messages=messages, tools=tools, model=model)
    return _call_ollama(messages=messages, tools=tools, model=model)


# ---------------------------------------------------------------------------
# Gemini implementation
# ---------------------------------------------------------------------------


def _call_gemini(
    messages: list[Message],
    tools: list[Callable[..., Any]] | None,
    model: str,
) -> LLMResponse:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to D:\\projects\\agents-lab\\.env")

    client = genai.Client(api_key=api_key)
    system_instruction, contents = _to_gemini_payload(messages)

    config_kwargs: dict[str, Any] = {}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    if tools:
        config_kwargs["tools"] = tools
        # Disable SDK auto-execution so our agent loop executes tools manually
        config_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            disable=True
        )

    raw = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
    )
    return _from_gemini_response(raw, model=model)


def _to_gemini_payload(
    messages: list[Message],
) -> tuple[str | None, list[types.Content]]:
    system_parts: list[str] = []
    contents: list[types.Content] = []
    i = 0

    while i < len(messages):
        m = messages[i]

        if m.role == "system":
            system_parts.append(m.content)
            i += 1

        elif m.role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=m.content)])
            )
            i += 1

        elif m.role == "assistant":
            parts: list[types.Part] = []
            if m.content:
                parts.append(types.Part.from_text(text=m.content))
            for tc in m.tool_calls:
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=tc.id or None,
                            name=tc.name,
                            args=tc.arguments,
                        ),
                        thought_signature=tc.thought_signature,
                    )
                )
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            i += 1

        elif m.role == "tool":
            # Group consecutive tool responses into one Content turn for parallel calls
            tool_parts: list[types.Part] = []
            while i < len(messages) and messages[i].role == "tool":
                tm = messages[i]
                try:
                    parsed = json.loads(tm.content)
                    response_dict = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    response_dict = {"result": tm.content}

                tool_parts.append(
                    types.Part.from_function_response(
                        name=tm.tool_name or "",
                        response=response_dict,
                    )
                )
                i += 1
            contents.append(types.Content(role="user", parts=tool_parts))

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def _from_gemini_response(raw: Any, model: str) -> LLMResponse:
    text_chunks: list[str] = []
    calls: list[ToolCall] = []

    candidate = raw.candidates[0] if getattr(raw, "candidates", None) else None
    parts = (candidate.content.parts if (candidate and candidate.content) else None) or []

    for part in parts:
        if part.text and not getattr(part, "thought", False):
            text_chunks.append(part.text)
        elif part.function_call:
            fc = part.function_call
            calls.append(
                ToolCall(
                    id=fc.id or f"call_{len(calls)}",
                    name=fc.name,
                    arguments=dict(fc.args) if fc.args else {},
                    thought_signature=getattr(part, "thought_signature", None),
                )
            )

    usage_meta = getattr(raw, "usage_metadata", None)
    return LLMResponse(
        message=Message.assistant(
            content="\n".join(text_chunks).strip(),
            tool_calls=calls,
        ),
        provider="gemini",
        model=model,
        usage={
            "input_tokens": getattr(usage_meta, "prompt_token_count", 0) or 0,
            "output_tokens": getattr(usage_meta, "candidates_token_count", 0) or 0,
        },
    )


# ---------------------------------------------------------------------------
# Ollama implementation
# ---------------------------------------------------------------------------


def _call_ollama(
    messages: list[Message],
    tools: list[Callable[..., Any]] | None,
    model: str,
) -> LLMResponse:
    ollama_messages = _to_ollama_messages(messages)
    raw = ollama.chat(
        model=model,
        messages=ollama_messages,
        tools=tools or None,
    )
    return _from_ollama_response(raw, model=model)


def _to_ollama_messages(messages: list[Message]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for m in messages:
        if m.role in ("system", "user"):
            formatted.append({"role": m.role, "content": m.content})
        elif m.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": m.content}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in m.tool_calls
                ]
            formatted.append(entry)
        elif m.role == "tool":
            formatted.append(
                {
                    "role": "tool",
                    "tool_name": m.tool_name or "",
                    "content": m.content,
                }
            )
    return formatted


def _from_ollama_response(raw: Any, model: str) -> LLMResponse:
    msg = raw.message
    calls = [
        ToolCall(
            id=f"call_{i}",
            name=tc.function.name,
            arguments=dict(tc.function.arguments),
        )
        for i, tc in enumerate(msg.tool_calls or [])
    ]
    return LLMResponse(
        message=Message.assistant(content=(msg.content or "").strip(), tool_calls=calls),
        provider="ollama",
        model=model,
        usage={
            "input_tokens": getattr(raw, "prompt_eval_count", 0) or 0,
            "output_tokens": getattr(raw, "eval_count", 0) or 0,
        },
    )
