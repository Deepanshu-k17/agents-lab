import re
import time
from ReAct import run_agent

TASKS = [
    (
        "Who leads Project Atlas, and what is their annual on-call stipend in INR?",
        [309120],
        ["priya"],
    ),
    (
        "Compare Project Atlas's discounted CloudCo annual quote (with its primary region surcharge) "
        "against its annual cloud budget cap. Is it over or under, and by how much in USD?",
        [51004.8, 3004.8],
        ["over"],
    ),
    (
        "What is Project Beacon's total budget with its contingency reserve, "
        "and how much is that per person on the Beacon team in USD?",
        [69000, 13800],
        [],
    ),
    (
        "What is the total SLA credit owed from Project Beacon's Q4 outage, "
        "and what percentage of Beacon's base budget (without contingency) is that?",
        [11700, 19.5],
        [],
    ),
    (
        "What is the total per-diem allowance for Project Atlas's Tokyo summit in both INR and JPY?",
        [138600, 250800],
        [],
    ),
]


def has_number(text, target, tol=0.5):
    nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
    return any(abs(n - target) <= tol for n in nums)


passed = 0
for i, (question, numbers, words) in enumerate(TASKS, start=1):
    print(f"\n=== Task {i} ===")
    try:
        answer = run_agent(question, max_steps=10)
    except RuntimeError as e:
        print(f"FAIL ({e})")
    else:
        print(f"Answer: {answer}")
        ok = all(has_number(answer, n) for n in numbers) and all(
            w in answer.lower() for w in words
        )
        print("PASS" if ok else "FAIL")
        passed += int(ok)

    time.sleep(2)

print("\n=== Step limit check (max_steps=2) ===")
try:
    run_agent(TASKS[1][0], max_steps=2)
    cap_ok = False
except RuntimeError as e:
    print(f"Caught expected limit error: {e}")
    cap_ok = True

print(f"\nSummary: {passed}/{len(TASKS)} tasks passed | step limit: {'PASS' if cap_ok else 'FAIL'}")