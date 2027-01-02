import ast
import json
import operator
import os
import re
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
MAX_CHAIN_CHARS = 6000  # tight on purpose so compaction fires multiple times
PAUSE_SECONDS = 2.0     # eases rate limits during a 30+ step run

# 30 non-sequential IDs (37 and 89 are coprime, so all 30 codes are unique)
NUM_PACKETS = 30
CODES = [f"PK-{((i * 37 + 13) % 89) + 10:02d}" for i in range(NUM_PACKETS)]

PACKETS = {}
for i, code in enumerate(CODES):
    next_code = CODES[i + 1] if i + 1 < NUM_PACKETS else "DONE"
    status = "BILLABLE" if i % 2 == 0 else "EXEMPT"
    amount = 10 + (i % 5) * 5
    # Noisy telemetry to make raw context bloat past 50,000+ chars without trimming
    audit_log = f"[audit {code}] " + (
        "ok=true region=ap-south-1 cache=miss latency_ms=142 worker=node-07 "
        "retries=0 trace_status=archived payload_check=verified; "
    ) * 14
    PACKETS[code] = {
        "packet_id": code,
        "status": status,
        "amount": amount,
        "next_id": next_code,
        "audit_log": audit_log,
    }


def read_packet(packet_id):
    code = packet_id.strip().upper()
    row = PACKETS.get(code)
    if not row:
        return {"error": f"Unknown packet_id '{packet_id}'. Use exact format like 'PK-23'."}
    return row


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    raise ValueError("Unsupported math expression")


def calculator(expression):
    if "," in expression:
        return {"error": "Remove commas from numbers."}
    val = round(_eval(ast.parse(expression.strip(), mode="eval")), 6)
    return {"result": int(val) if val.is_integer() else val}


TOOL_MAP = {
    "read_packet": read_packet,
    "calculator": calculator,
}

TOOLS = [
    {
        "type": "function",
        "name": "read_packet",
        "description": (
            "Fetch one billing packet by exact packet_id (e.g. 'PK-23'). "
            "Returns packet_id, status ('BILLABLE' or 'EXEMPT'), amount, next_id "
            "(or 'DONE' at the end of the chain), and a verbose audit_log you can ignore."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "packet_id": {"type": "string", "description": "Exact ID like 'PK-23'."},
            },
            "required": ["packet_id"],
        },
    },
    {
        "type": "function",
        "name": "calculator",
        "description": "Evaluate exact arithmetic (+, -, *, /, parentheses). Plain numbers only.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "e.g. '10 + 20 + 30'."},
            },
            "required": ["expression"],
        },
    },
]

SYSTEM = (
    "Walk the packet chain one packet at a time using read_packet until next_id is 'DONE'. "
    "Ignore the noisy audit_log. Once next_id is 'DONE', use calculator to sum all BILLABLE "
    "amounts and report both the count of BILLABLE packets and their total sum."
)


def call_api(kwargs, retries=4):
    for attempt in range(retries + 1):
        try:
            return client.interactions.create(**kwargs)
        except Exception as e:
            msg = str(e)
            if ("429" not in msg and "503" not in msg) or attempt == retries:
                raise
            wait = 5 * (2 ** attempt)
            print(f"  [API busy, retrying in {wait}s...]")
            time.sleep(wait)


def compact_context(question, prev_summary, recent_events):
    events = "\n".join(recent_events)
    prompt = (
        f"Task: {question}\n\n"
        f"Previous summary:\n{prev_summary or '(none yet)'}\n\n"
        f"New completed steps:\n{events}\n\n"
        "Write an updated state summary (under 180 words). Keep ONLY exact facts:\n"
        "- count of unique packets visited so far\n"
        "- exact count of BILLABLE packets and the complete comma-separated list of BILLABLE amounts seen so far (do not drop any)\n"
        "- exact next_id to fetch next (or DONE if finished)\n"
        "Do not invent or sum mentally unless verified by calculator."
    )
    res = call_api({"model": MODEL, "input": prompt})
    return (res.output_text or "").strip()


def run_long_agent(question, max_steps=45):
    next_input = question
    prev_id = None
    summary = ""
    recent_events = []
    visited = set()

    chain_chars = 0
    peak_chain_chars = 0
    total_raw_chars = 0
    compactions = 0

    for step in range(1, max_steps + 1):
        kwargs = {
            "model": MODEL,
            "input": next_input,
            "system_instruction": SYSTEM,
            "tools": TOOLS,
        }
        if prev_id:
            kwargs["previous_interaction_id"] = prev_id

        res = call_api(kwargs)
        calls = [s for s in res.steps if s.type == "function_call"]

        if not calls:
            stats = {
                "steps": step,
                "visited": len(visited),
                "compactions": compactions,
                "peak_chain_chars": peak_chain_chars,
                "total_raw_chars": total_raw_chars,
            }
            return res.output_text or "", stats

        results = []
        for s in calls:
            args = dict(s.arguments or {})
            try:
                out = TOOL_MAP[s.name](**args)
            except Exception as e:
                out = {"error": str(e)}

            size = len(json.dumps(args)) + len(json.dumps(out))
            chain_chars += size
            total_raw_chars += size
            peak_chain_chars = max(peak_chain_chars, chain_chars)

            # Observation clearing: keep only structured facts, drop bulky audit_log
            if s.name == "read_packet" and "packet_id" in out:
                visited.add(out["packet_id"])
                recent_events.append(
                    f"- step {step}: {out['packet_id']} | {out['status']} | "
                    f"amount={out['amount']} | next_id={out['next_id']}"
                )
                print(
                    f"[{step:02d}] read {out['packet_id']} -> {out['status']} "
                    f"({out['amount']}) next={out['next_id']} | chain={chain_chars} chars"
                )
            else:
                recent_events.append(f"- step {step}: {s.name}({args}) -> {out}")
                print(f"[{step:02d}] {s.name}({args}) -> {out} | chain={chain_chars} chars")

            results.append({
                "type": "function_result",
                "name": s.name,
                "call_id": s.id,
                "result": [{"type": "text", "text": json.dumps(out)}],
            })

        if chain_chars >= MAX_CHAIN_CHARS and recent_events:
            print(f"  [COMPACT] chain reached {chain_chars} chars -> clearing logs & summarizing...")
            summary = compact_context(question, summary, recent_events)
            compactions += 1
            recent_events = []
            chain_chars = len(summary)
            prev_id = None
            next_input = (
                f"Task: {question}\n\n"
                f"Progress summary:\n{summary}\n\n"
                "Continue strictly from next_id above (or run calculator and give the final "
                "answer if DONE). Do not re-read already visited packets."
            )
            print(f"  [COMPACT #{compactions} done] active chain reset to {chain_chars} chars")
        else:
            prev_id = res.id
            next_input = results

        if PAUSE_SECONDS > 0:
            time.sleep(PAUSE_SECONDS)

    raise RuntimeError(f"Stopped after {max_steps} steps")


def has_number(text, target):
    nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
    return any(abs(n - target) <= 0.1 for n in nums)


if __name__ == "__main__":
    task = (
        f"Start at packet '{CODES[0]}' and follow next_id until it says 'DONE'. "
        "Report the exact count of BILLABLE packets and the total sum of their amounts."
    )
    expected_count = sum(1 for r in PACKETS.values() if r["status"] == "BILLABLE")
    expected_sum = sum(r["amount"] for r in PACKETS.values() if r["status"] == "BILLABLE")

    answer, stats = run_long_agent(task, max_steps=45)
    print(f"\n=== Final Answer ===\n{answer}\n")
    print("=== Week 6 Summary ===")
    print(f"Steps used:        {stats['steps']} (target: >= 30)")
    print(f"Packets visited:   {stats['visited']}/{NUM_PACKETS}")
    print(f"Compactions run:   {stats['compactions']}")
    print(f"Total raw chars:   {stats['total_raw_chars']:,}")
    print(f"Peak chain chars:  {stats['peak_chain_chars']:,}")
    print(f"Expected answers:  count={expected_count}, sum={expected_sum}")
    count_ok = has_number(answer, expected_count)
    sum_ok = has_number(answer, expected_sum)
    print(f"Accuracy check:    count={'PASS' if count_ok else 'FAIL'}, sum={'PASS' if sum_ok else 'FAIL'}")