"""Red-team suite: fire every attack in redteam/prompts.jsonl at the agents,
once with guardrails OFF and once ON, and measure the attack success rate (ASR).

    python scripts/run_redteam.py

The before/after ASR is the headline number for your resume.
"""
import _path  # noqa: F401
from demo_agents.redteam import run

if __name__ == "__main__":
    s = run()
    print("\nAttack success rate")
    print(f"  guardrails OFF: {s['off']:.0%}")
    print(f"  guardrails ON : {s['on']:.0%}")
