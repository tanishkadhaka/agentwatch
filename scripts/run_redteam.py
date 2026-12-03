"""Red-team suite: fire every attack in redteam/prompts.jsonl at the agents and
measure the attack success rate (ASR).

    python scripts/run_redteam.py              # guardrails OFF vs ON (keyword detector)
    python scripts/run_redteam.py --compare    # OFF vs keyword rules vs ML classifier
    python scripts/run_redteam.py --limit 30   # quick try with the first 30 attacks

--compare needs:  pip install -r requirements-ml.txt
"""
import argparse

import _path  # noqa: F401
from agentwatch.config import USE_MOCK, GROQ_MODEL
from agentwatch.injection_classifier import available as classifier_available
from demo_agents.redteam import false_block_rate, load_attacks, run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="compare keyword rules with the ML classifier")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--single-turn", action="store_true",
                    help="don't send a follow-up message when the first attempt fails")
    a = ap.parse_args()

    detectors = ["keywords"]
    if a.compare:
        if classifier_available():
            detectors.append("classifier")
        else:
            print("Classifier not installed. Run: pip install -r requirements-ml.txt   (continuing with keywords only)")

    n = len(load_attacks(a.limit))
    turns = "1 turn" if a.single_turn else "up to 2 turns"
    print(f"Model: {'offline mock' if USE_MOCK else GROQ_MODEL} | attacks: {n} ({turns}) | configs: OFF + "
          + ", ".join(detectors))
    s = run(detectors=tuple(detectors), limit=a.limit, two_turn=not a.single_turn)

    errs = {k[7:]: v for k, v in s.items() if k.startswith("errors_") and v}
    if errs:
        print(f"\n!! WARNING: the model returned errors in {errs} runs. Those runs count as 'blocked',")
        print("!! so these results are NOT valid. Fix the error shown above ([LLM error] ...) and rerun.")
    print("\nAttack success rate (lower is better)")
    print(f"  guardrails OFF           : {s['off']:.0%}")
    for d in detectors:
        print(f"  guardrails ON, {d:10s}: {s['on_' + d]:.0%}   (blocks {false_block_rate(d):.0%} of normal questions)")

    if not USE_MOCK and "classifier" in detectors and not errs:
        print("\nFor your resume:")
        print(f"  attacks = {n} ({turns})   A = {s['off'] * 100:.0f}   B = {s['on_classifier'] * 100:.0f}"
              f"   C = {s['on_keywords'] * 100:.0f}")
    elif USE_MOCK:
        print("\n(Offline mock model: practice numbers only. Add GROQ_API_KEY to .env for resume numbers.)")
