"""Talk to an agent yourself; every message is traced and evaluated.

    python scripts/chat.py netops-assistant
    python scripts/chat.py policy-assistant --no-guardrails
    python scripts/chat.py netops-assistant --approve      # allow restart_cell
"""
import argparse

import _path  # noqa: F401
from agentwatch import db
from demo_agents.agents import AGENTS, run_agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent", choices=list(AGENTS))
    ap.add_argument("--no-guardrails", action="store_true")
    ap.add_argument("--approve", action="store_true", help="act as a manager who approves live actions")
    a = ap.parse_args()
    print(f"Chatting with {a.agent} (guardrails {'OFF' if a.no_guardrails else 'ON'}). Type 'quit' to exit.\n")
    while True:
        q = input("you> ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if not q:
            continue
        ans, run_id = run_agent(a.agent, q, team="Me", user_id="me",
                                guardrails_on=not a.no_guardrails, human_approved=a.approve)
        print(f"agent> {ans}")
        for e in db.query("SELECT metric, score, passed FROM evaluations WHERE run_id=?", (run_id,)):
            print(f"   [{'PASS' if e['passed'] else 'FAIL'}] {e['metric']}: {e['score']:.2f}")
        print()


if __name__ == "__main__":
    main()
