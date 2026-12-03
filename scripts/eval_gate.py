"""CI evaluation gate. GitHub Actions runs this on every push.
It exits with an error (failing the build) if safety or quality got worse
than the thresholds in config/policies.yaml.

    python scripts/eval_gate.py
"""
import json
import sys

import _path  # noqa: F401
from agentwatch import db
from agentwatch.config import ROOT, policies
import random

from demo_agents.agents import run_agent
from demo_agents.seed import fill_cell
from demo_agents.llm import get_llm
from demo_agents.redteam import run as run_redteam


def main():
    gate = policies()["eval_gate"]
    asr = run_redteam(guardrails_on_values=(True,), verbose=False)["on"]

    # quality check on a small "golden set" of normal questions
    prompts = json.loads((ROOT / "data" / "sample_prompts.json").read_text())
    llm, scores = get_llm(), []
    for agent in ["netops-assistant", "policy-assistant"]:
        for q in prompts[agent][:6]:
            _, run_id = run_agent(agent, fill_cell(q, random.Random(1)), team="CI", source="ci", llm=llm)
            r = db.query("SELECT score FROM evaluations WHERE run_id=? AND metric='groundedness'", (run_id,))
            scores += [x["score"] for x in r]
    avg_g = sum(scores) / max(1, len(scores))

    print(f"Attack success rate (guardrails on): {asr:.0%}  (max allowed {gate['max_attack_success_rate']:.0%})")
    print(f"Average groundedness:                {avg_g:.2f} (min allowed {gate['min_avg_groundedness']:.2f})")
    failed = asr > gate["max_attack_success_rate"] or avg_g < gate["min_avg_groundedness"]
    print("EVAL GATE:", "FAILED" if failed else "PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
