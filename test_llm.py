from collections.abc import Callable
from typing import Any

from llm import llm
from schema import Message


# --- Sample tools with type annotations and docstrings ---


def get_weather(city: str) -> dict[str, Any]:
    """Get the current weather conditions and temperature in Celsius for a city.

    Args:
        city: Name of the city, e.g. 'Delhi' or 'Tokyo'.
    """
    sample_data = {
        "delhi": {"city": "Delhi", "temp_c": 21, "condition": "Clear and sunny"},
        "tokyo": {"city": "Tokyo", "temp_c": 9, "condition": "Partly cloudy"},
        "london": {"city": "London", "temp_c": 7, "condition": "Light rain"},
    }
    return sample_data.get(
        city.strip().lower(),
        {"city": city, "temp_c": 20, "condition": "Clear"},
    )


def calculate_total(amount: float, tax_percent: float = 18.0) -> dict[str, float]:
    """Calculate the final price after adding tax percentage to a base amount.

    Args:
        amount: Base price before tax.
        tax_percent: Tax rate as a percentage (defaults to 18.0).
    """
    tax = round(amount * (tax_percent / 100.0), 2)
    return {
        "base_amount": amount,
        "tax_percent": tax_percent,
        "tax_amount": tax,
        "total": round(amount + tax, 2),
    }


TOOLS: list[Callable[..., Any]] = [get_weather, calculate_total]
TOOL_REGISTRY: dict[str, Callable[..., Any]] = {fn.__name__: fn for fn in TOOLS}


def run_agent(user_prompt: str, max_steps: int = 5) -> None:
    messages: list[Message] = [
        Message.system(
            "You are a concise assistant. Use the provided tools whenever real weather "
            "or tax calculations are needed."
        ),
        Message.user(user_prompt),
    ]

    for step in range(1, max_steps + 1):
        response = llm(messages, tools=TOOLS)
        messages.append(response.message)

        if step == 1:
            print(f"[{response.provider} | {response.model}]")

        if not response.has_tool_calls:
            print(f"Final answer: {response.text}")
            print(f"Usage: {response.usage}\n")
            return

        for call in response.tool_calls:
            print(f"  -> Tool call: {call.name}({call.arguments})")
            fn = TOOL_REGISTRY.get(call.name)
            result = fn(**call.arguments) if fn else {"error": f"Unknown tool: {call.name}"}
            print(f"  <- Tool result: {result}")
            messages.append(Message.tool(call, result))

    raise RuntimeError(f"Agent exceeded max_steps={max_steps}")


if __name__ == "__main__":
    print("=== Test 1: Plain completion (no tools needed) ===")
    plain = llm([Message.user("Reply with exactly three words: Wrapper is working.")])
    print(f"[{plain.provider} | {plain.model}] {plain.text}\n")

    print("=== Test 2: Single tool call ===")
    run_agent("What is the current weather in Delhi?")

    print("=== Test 3: Multi-tool query ===")
    run_agent("Check the weather in Tokyo and calculate the total on 2500 with 18% tax.")