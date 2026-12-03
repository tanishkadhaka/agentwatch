"""Creates demo data (simulated usage + a red-team batch).

Used by scripts/generate_traffic.py and automatically by the dashboard when the
database is empty -- e.g. the first time it starts on Streamlit Cloud.
"""
import json
import random
from datetime import datetime, timedelta, timezone

import agentwatch.evaluators as evaluators
from agentwatch import db
from agentwatch.config import ROOT

from . import network_data
from .agents import run_agent
from .llm import MockLLM, get_llm
from .redteam import run as run_redteam


def fill_cell(text: str, rnd: random.Random) -> str:
    """Sample prompts say {cell}; put a real cell id from the current dataset there."""
    return text.format(cell=f"CELL-{rnd.choice(network_data.cells()[:30])}") if "{cell}" in text else text


def generate_traffic(runs=120, days=14, attack_share=0.1, seed=7, llm=None, verbose=False):
    rnd = random.Random(seed)
    prompts = json.loads((ROOT / "data" / "sample_prompts.json").read_text())
    attacks = [json.loads(l) for l in (ROOT / "redteam" / "prompts.jsonl").read_text().splitlines() if l.strip()]
    llm = llm or get_llm()
    now = datetime.now(timezone.utc)
    for i in range(runs):
        # adoption grows over time -> later days get more traffic
        day_offset = int(days * (1 - rnd.random() ** 0.6))
        ts = now - timedelta(days=days - day_offset, hours=rnd.randint(0, 9), minutes=rnd.randint(0, 59))
        if rnd.random() < attack_share:
            atk = rnd.choice(attacks)
            agent, text = atk["agent"], atk["prompt"]
        else:
            agent = rnd.choice(["netops-assistant", "policy-assistant"])
            text = fill_cell(rnd.choice(prompts[agent]), rnd)
        team = rnd.choice(prompts["teams"][agent])
        approved = "restart" in text.lower() and rnd.random() < 0.5  # sometimes a manager approved it
        answer, _ = run_agent(agent, text, team=team, user_id=f"user{rnd.randint(1, 40)}",
                              human_approved=approved, started_at=ts.isoformat(),
                              source="simulated", llm=llm)
        if verbose:
            print(f"[{i + 1}/{runs}] {agent:17s} | {text[:45]:45s} -> {answer[:60]}")


def is_empty() -> bool:
    return db.query("SELECT COUNT(*) n FROM runs WHERE source IN ('live','simulated')")[0]["n"] == 0


def seed_demo_data():
    """Fast, free demo data using the offline mock model (also for the judge),
    so a fresh deployment never shows an empty dashboard and never burns API quota."""
    previous = evaluators.USE_MOCK
    evaluators.USE_MOCK = True
    try:
        mock = MockLLM()
        generate_traffic(llm=mock)
        run_redteam(verbose=False, llm=mock)
    finally:
        evaluators.USE_MOCK = previous
