import ast
import json
import operator
import re
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()
MODEL = "gemini-3.6-flash"

DOCS = [
    ("Project Atlas Overview", "Project Atlas is led by Priya Nair. Targets India and Japan. Annual cloud budget cap is $48,000."),
    ("Project Beacon Overview", "Project Beacon is led by Rohan Mehta. Replaces legacy billing in Germany. Launched March 15, 2025 with a 15% contingency reserve added on top of its base budget."),
    ("Cloud Hosting Policy", "Regional compliance surcharge on annual hosting bill (after discounts): Japan 10%, India 5%, Germany 12%."),
    ("Vendor Renewal Memo", "Project Atlas CloudCo hosting quote is $4,200/month (12 months before surcharges). Annual upfront payment gets an 8% discount before regional surcharges."),
    ("On-Call Stipend Policy", "Engineering leads get an annual on-call stipend of 4% of base salary, paid in INR using fx_rates."),
    ("Q4 Incident Postmortem", "Project Beacon outage recovery took 4 hours. Each hour after the first hour gives a $650 SLA credit per affected customer. 6 enterprise customers were affected."),
    ("Team Travel Guidelines", "International per-diem is $110/day/person (domestic India is INR 3,200/day/person). Project Atlas Tokyo summit lasts 5 days for Priya Nair plus 2 backend engineers."),
]

TABLES = {
    "employees": {
        "priya nair": {"role": "Lead Architect", "base_salary_usd": 92000, "location": "Bengaluru", "project": "Atlas"},
        "rohan mehta": {"role": "Staff Engineer", "base_salary_usd": 105000, "location": "Pune", "project": "Beacon"},
        "aisha khan": {"role": "Backend Engineer", "base_salary_usd": 78000, "location": "Delhi", "project": "Atlas"},
    },
    "projects": {
        "atlas": {"code": "ATL-01", "base_budget_usd": 48000, "headcount": 4, "primary_region": "Japan"},
        "beacon": {"code": "BCN-02", "base_budget_usd": 60000, "headcount": 5, "primary_region": "Germany"},
    },
    "fx_rates": {
        "usd_to_inr": {"pair": "USD/INR", "rate": 84.0},
        "eur_to_usd": {"pair": "EUR/USD", "rate": 1.08},
        "usd_to_jpy": {"pair": "USD/JPY", "rate": 152.0},
    },
}

STOP = {"the", "is", "in", "for", "of", "a", "an", "and", "to", "on", "what", "by"}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def search_docs(query):
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOP]
    scored = []
    for title, content in DOCS:
        score = sum((2 if w in title.lower() else 0) + (1 if w in content.lower() else 0) for w in words)
        if score:
            scored.append((score, {"title": title, "content": content}))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return {"matches": [], "available_titles": [t for t, _ in DOCS]}
    return {"matches": [d for _, d in scored[:2]]}


def lookup_table(table, key=""):
    records = TABLES.get(table.strip().lower())
    if not records:
        return {"error": f"Unknown table '{table}'.", "available_tables": list(TABLES)}
    k = key.strip().lower()
    if not k:
        return records
    if k in records:
        return records[k]
    for name, row in records.items():
        if k in name or name in k:
            return {name: row}
    return {"error": f"'{key}' not found in {table}.", "available_keys": list(records)}


def _calc(node):
    if isinstance(node, ast.Expression):
        return _calc(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _calc(node.operand)
        return val if isinstance(node.op, ast.UAdd) else -val
    raise ValueError("Unsupported math expression")


def calculator(expression):
    if "," in expression:
        return {"error": "Remove commas from numbers."}
    val = round(_calc(ast.parse(expression.strip(), mode="eval")), 6)
    return {"result": int(val) if val.is_integer() else val}


TOOL_MAP = {
    "search_docs": search_docs,
    "lookup_table": lookup_table,
    "calculator": calculator,
}

TOOLS = [
    {
        "type": "function",
        "name": "search_docs",
        "description": (
            "Search internal memos and policies (project leads, cloud quotes, discounts, "
            "regional surcharges, stipend rules, SLA postmortem, travel per-diem). "
            "Returns the top 2 word-overlap matches, so use 1-3 short keywords and don't "
            "repeat a search. For salaries, headcount, base budgets, primary regions, or "
            "FX rates, use lookup_table instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "1-3 keywords, e.g. 'stipend policy' or 'vendor renewal'.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "lookup_table",
        "description": (
            "Read rows from structured tables:\n"
            "- employees ('priya nair', 'rohan mehta', 'aisha khan'): role, base_salary_usd, location, project\n"
            "- projects ('atlas', 'beacon'): code, base_budget_usd, headcount, primary_region\n"
            "- fx_rates ('usd_to_inr', 'eur_to_usd', 'usd_to_jpy'): pair, rate\n"
            "Leave key empty to return the whole table in one call. "
            "For policy percentages, leads, quotes, or SLA rules, use search_docs instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "table": {
                    "type": "string",
                    "enum": ["employees", "projects", "fx_rates"],
                    "description": "Table to query.",
                },
                "key": {
                    "type": "string",
                    "description": "Lowercase key (e.g. 'priya nair', 'atlas', 'usd_to_inr'), or '' for all rows.",
                },
            },
            "required": ["table"],
        },
    },
    {
        "type": "function",
        "name": "calculator",
        "description": (
            "Run exact arithmetic (+, -, *, /, //, %, **, parentheses). "
            "Combine the full formula into one expression once you have all numbers "
            "instead of chaining separate calls. Plain numbers only—no commas, '$', or '%' "
            "(write 0.08 instead of 8%)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Single expression, e.g. '(5000 * 12 * 0.90) * 1.05 - 50000'.",
                }
            },
            "required": ["expression"],
        },
    },
]

SYSTEM = (
    "Use calculator for math (combine steps into one expression when possible). "
    "Do not repeat a search or lookup that already returned what you need. "
    "Base your answer only on tool results."
)


def run_agent(question, max_steps=10):
    next_input = question
    prev_id = None

    for step in range(1, max_steps + 1):
        kwargs = {
            "model": MODEL,
            "input": next_input,
            "system_instruction": SYSTEM,
            "tools": TOOLS,
        }
        if prev_id:
            kwargs["previous_interaction_id"] = prev_id

        res = client.interactions.create(**kwargs)
        calls = [s for s in res.steps if s.type == "function_call"]

        if not calls:
            return res.output_text

        for s in res.steps:
            if s.type == "model_output":
                for part in s.content or []:
                    if getattr(part, "text", None):
                        print(f"[{step}] {part.text}")

        results = []
        for s in calls:
            args = dict(s.arguments or {})
            print(f"  -> {s.name}({args})")
            try:
                out = TOOL_MAP[s.name](**args)
            except Exception as e:
                out = {"error": str(e)}
            print(f"  <- {out}")

            results.append({
                "type": "function_result",
                "name": s.name,
                "call_id": s.id,
                "result": [{"type": "text", "text": json.dumps(out)}],
            })

        prev_id = res.id
        next_input = results

    raise RuntimeError(f"Stopped after {max_steps} steps")


if __name__ == "__main__":
    print(run_agent("Who leads Project Atlas, and what is their annual on-call stipend in INR?"))