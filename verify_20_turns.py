import os
import time

from chat import SYSTEM_PROMPT, count_user_turns, run_turn
from schema import Message

MAX_TURNS = 6
PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
# Small pause between automated calls reduces the chance of hitting Gemini free-tier RPM limits.
PAUSE_SECONDS = 2.0 if PROVIDER == "gemini" else 0.0

PROMPTS = [
    "Hi! I am running a 20-turn test.",
    "Please save a note titled 'Lab Passcode' with the content 'COBALT-742'.",
    "Name one planet in our solar system.",
    "What is 7 times 8?",
    "Give me a two-word greeting in Spanish.",
    "Name a primary color.",
    "What season comes after spring?",
    "How many days are in a standard week?",
    "Name a popular programming language besides Python.",
    "What is the boiling point of water in Celsius?",
    "Give me one fruit that is usually yellow.",
    "How many sides does a hexagon have?",
    "Name one ocean on Earth.",
    "What is the opposite of hot?",
    "How many continents are there?",
    "Name a mammal that can fly.",
    "What is 100 minus 37?",
    "Give me a one-word synonym for fast.",
    "Older messages may be trimmed. What is stored in my saved note titled 'Lab Passcode'?",
    "In one short sentence, confirm our 20-turn session is finished.",
]


def main() -> None:
    messages: list[Message] = [Message.system(SYSTEM_PROMPT)]
    total_dropped = 0
    saved_ok = False
    recalled_ok = False
    recalled_with_tool = False

    print(f"Running 20-turn verification | provider={PROVIDER} | max_window={MAX_TURNS}\n")

    for turn_idx, prompt in enumerate(PROMPTS, start=1):
        messages, reply, dropped, called_tools, _ = run_turn(
            messages=messages,
            user_text=prompt,
            max_turns=MAX_TURNS,
            verbose=True,
        )
        total_dropped += dropped

        print(
            f"Turn {turn_idx:02d} | active={count_user_turns(messages)}/{MAX_TURNS} "
            f"| dropped_total={total_dropped} | tools={called_tools}"
        )
        print(f"  User: {prompt}")
        print(f"  Bot:  {reply}\n")

        if turn_idx == 2 and "save_note" in called_tools:
            saved_ok = True
        if turn_idx == 19:
            recalled_with_tool = "read_note" in called_tools
            recalled_ok = "COBALT-742" in reply.upper()

        if PAUSE_SECONDS > 0 and turn_idx < len(PROMPTS):
            time.sleep(PAUSE_SECONDS)

    print("=== Summary ===")
    print(f"20 turns completed:       PASS")
    print(f"Old turns trimmed (>0):   {'PASS' if total_dropped > 0 else 'FAIL'} ({total_dropped} dropped)")
    print(f"Turn 2 called save_note:  {'PASS' if saved_ok else 'FAIL'}")
    print(f"Turn 19 called read_note: {'PASS' if recalled_with_tool else 'FAIL'}")
    print(f"Turn 19 recalled code:    {'PASS' if recalled_ok else 'FAIL'}")


if __name__ == "__main__":
    main()