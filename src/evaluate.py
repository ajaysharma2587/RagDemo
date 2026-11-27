import json
from agent import MAAAPolicyAgent

EVAL_CASES = [
    {"id": "T01", "q": "How many days in advance do I need to submit Form WFA-9?", "must_contain": "14 days"},
    {"id": "T02", "q": "I live 30 km from Bengaluru. Which days in-office & core hours?", "must_contain": "Tuesdays and Thursdays"},
    {"id": "T03", "q": "What is the Home Office stipend in INR and does it roll over?", "must_contain": "70,000"},
    {"id": "T04", "q": "What is the P0 outage acknowledgment and bridge SLA?", "must_contain": "5 minutes"},
    {"id": "T05", "q": "What is MAAA's paternity leave policy?", "must_contain": "don't have information"}
]

def run_benchmark():
    agent = MAAAPolicyAgent()
    passed = 0
    for tc in EVAL_CASES:
        out = agent.ask(tc["q"])
        ok = tc["must_contain"].lower() in out["answer"].lower()
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {tc['id']}: {out['answer']}")
    print(f"Final Benchmark Score: {passed}/{len(EVAL_CASES)} Passed")

if __name__ == "__main__":
    run_benchmark()