"""Simulate real usage: many employees from different teams using the agents
over the last N days. This fills the dashboard with data.

    python scripts/generate_traffic.py --runs 120 --days 14
"""
import argparse

import _path  # noqa: F401
from agentwatch.config import USE_MOCK
from demo_agents.llm import get_llm
from demo_agents.seed import generate_traffic

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=120)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--attack-share", type=float, default=0.1, help="fraction of adversarial requests")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    llm = get_llm()
    print(f"Using {'MOCK (offline)' if USE_MOCK else 'Groq: ' + llm.model} LLM")
    generate_traffic(a.runs, a.days, a.attack_share, a.seed, llm=llm, verbose=True)
