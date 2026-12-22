from collections.abc import Callable
import json
import os
from pathlib import Path
from typing import Any

from llm import llm
from schema import Message

NOTES_PATH = Path(__file__).resolve().parent / "notes.json"
MAX_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

SYSTEM_PROMPT = (
    "You are a concise, helpful CLI assistant. "
    "Use save_note whenever the user asks you to save or remember a note permanently. "
    "Use read_note whenever the user asks about a saved note or a fact not visible "
    "in the recent conversation history. Keep normal replies to 1-2 sentences."
)


# ---------------------------------------------------------------------------
# Tools (persistent local notes backed by notes.json)
# ---------------------------------------------------------------------------


def _load_notes() -> dict[str, str]:
    if not NOTES_PATH.exists():
        return {}
    try:
        data = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_notes(notes: dict[str, str]) -> None:
    NOTES_PATH.write_text(
        json.dumps(notes, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_note(title: str, content: str) -> dict[str, Any]:
    """Save a note to disk so it stays available even after old chat turns are trimmed.

    Args:
        title: Short unique label for the note, e.g. 'Lab Passcode'.
        content: Text body to store under that title.
    """
    clean_title = title.strip()
    if not clean_title:
        return {"error": "Note title cannot be empty."}

    notes = _load_notes()
    notes[clean_title] = content.strip()
    _write_notes(notes)
    return {
        "status": "saved",
        "title": clean_title,
        "total_notes": len(notes),
    }


def read_note(title: str = "") -> dict[str, Any]:
    """Read a previously saved note by title, or list all notes if title is empty.

    Args:
        title: Title of the note to retrieve. Leave blank to list all saved notes.
    """
    notes = _load_notes()
    if not notes:
        return {"notes": {}, "message": "No notes saved yet."}

    query = title.strip().lower()
    if not query:
        return {"titles": list(notes.keys()), "notes": notes}

    for key, value in notes.items():
        if key.lower() == query:
            return {"title": key, "content": value}

    for key, value in notes.items():
        if query in key.lower():
            return {"title": key, "content": value}

    return {
        "error": f"No note found matching '{title}'.",
        "available_titles": list(notes.keys()),
    }


TOOLS: list[Callable[..., Any]] = [save_note, read_note]
TOOL_REGISTRY: dict[str, Callable[..., Any]] = {fn.__name__: fn for fn in TOOLS}


# ---------------------------------------------------------------------------
# History trimming & turn inspection
# ---------------------------------------------------------------------------


def trim_history(
    messages: list[Message],
    max_turns: int,
) -> tuple[list[Message], int]:
    """Keep system prompt(s) plus the last `max_turns` complete user-anchored turns.

    Returns (trimmed_messages, dropped_turn_count).
    """
    system_msgs = [m for m in messages if m.role == "system"]
    convo_msgs = [m for m in messages if m.role != "system"]

    turns: list[list[Message]] = []
    for msg in convo_msgs:
        if msg.role == "user":
            turns.append([msg])
        elif turns:
            turns[-1].append(msg)
        # Drop any orphaned leading non-user messages safely.

    if len(turns) <= max_turns:
        return system_msgs + [m for turn in turns for m in turn], 0

    dropped_count = len(turns) - max_turns
    kept_turns = turns[-max_turns:]
    return system_msgs + [m for turn in kept_turns for m in turn], dropped_count


def count_user_turns(messages: list[Message]) -> int:
    return sum(1 for m in messages if m.role == "user")


def describe_roles(messages: list[Message]) -> str:
    tags: list[str] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            names = ",".join(tc.name for tc in m.tool_calls)
            tags.append(f"assistant(tc:{names})")
        elif m.role == "tool":
            tags.append(f"tool({m.tool_name})")
        else:
            tags.append(m.role)
    return " -> ".join(tags)


# ---------------------------------------------------------------------------
# Single-turn execution loop (leaves caller history untouched on API errors)
# ---------------------------------------------------------------------------


def run_turn(
    messages: list[Message],
    user_text: str,
    max_turns: int = MAX_TURNS,
    max_steps: int = 5,
    verbose: bool = True,
) -> tuple[list[Message], str, int, list[str], dict[str, int]]:
    working = list(messages)
    working.append(Message.user(user_text))
    working, dropped = trim_history(working, max_turns=max_turns)

    called_tools: list[str] = []
    last_usage: dict[str, int] = {}

    for _ in range(max_steps):
        response = llm(working, tools=TOOLS)
        working.append(response.message)
        last_usage = response.usage

        if not response.has_tool_calls:
            return working, response.text, dropped, called_tools, last_usage

        for call in response.tool_calls:
            called_tools.append(call.name)
            if verbose:
                print(f"  [tool ->] {call.name}({call.arguments})")

            fn = TOOL_REGISTRY.get(call.name)
            if fn is None:
                result: Any = {"error": f"Unknown tool: {call.name}"}
            else:
                try:
                    result = fn(**call.arguments)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}

            if verbose:
                print(f"  [tool <-] {result}")
            working.append(Message.tool(call, result))

    raise RuntimeError(f"Exceeded max_steps={max_steps} while handling tool calls.")


# ---------------------------------------------------------------------------
# Interactive CLI loop
# ---------------------------------------------------------------------------


def main() -> None:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    messages: list[Message] = [Message.system(SYSTEM_PROMPT)]
    turn_number = 0
    total_dropped = 0

    print(f"CLI Chatbot ready | provider={provider} | max_window={MAX_TURNS} turns")
    print("Commands: /history  /notes  /reset  /quit\n")

    while True:
        try:
            user_text = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_text:
            continue

        cmd = user_text.lower()
        if cmd in ("/quit", "exit", "quit"):
            print("Bye!")
            break
        if cmd == "/reset":
            messages = [Message.system(SYSTEM_PROMPT)]
            turn_number = 0
            total_dropped = 0
            print("[state] Conversation history cleared.\n")
            continue
        if cmd == "/notes":
            print(f"[notes] {json.dumps(_load_notes(), indent=2)}\n")
            continue
        if cmd == "/history":
            print(
                f"[history] total_turns={turn_number} | active_turns={count_user_turns(messages)} "
                f"| trimmed_turns={total_dropped} | messages={len(messages)}"
            )
            print(f"[roles]   {describe_roles(messages)}\n")
            continue

        try:
            messages, reply, dropped, _, _ = run_turn(
                messages=messages,
                user_text=user_text,
                max_turns=MAX_TURNS,
                verbose=True,
            )
        except Exception as exc:
            print(f"[error] {type(exc).__name__}: {exc}")
            print("[state] Turn rolled back; your prior history is intact.\n")
            continue

        turn_number += 1
        total_dropped += dropped
        print(f"Bot > {reply}")
        print(
            f"[Turn {turn_number} | window: {count_user_turns(messages)}/{MAX_TURNS} turns "
            f"({len(messages)} msgs) | trimmed total: {total_dropped}]\n"
        )


if __name__ == "__main__":
    main()