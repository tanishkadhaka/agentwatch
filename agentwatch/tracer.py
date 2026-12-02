"""Tracing: records everything an agent does during one request.

Usage inside any agent:

    with trace_run(agent_id="my-agent", team="RAN Ops", user_input=q) as tr:
        ...
        tr.log_step("tool", "get_cell_kpis", {"cell_id": "CELL-101"}, result)
        tr.add_tokens(prompt_tokens, completion_tokens)
        tr.finish(answer)

When the `with` block ends, the run and all its steps are saved to the database.
"""
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from . import db
from .config import policies


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = policies()["pricing"].get(model, {"input": 0, "output": 0})
    return (prompt_tokens * prices["input"] + completion_tokens * prices["output"]) / 1_000_000


class RunTrace:
    def __init__(self, agent_id, team, user_id, user_input, model, guardrails_on,
                 started_at=None, source="live"):
        self.run_id = new_id()
        self.agent_id = agent_id
        self.team = team
        self.user_id = user_id
        self.user_input = user_input
        self.model = model
        self.guardrails_on = guardrails_on
        self.source = source
        self.started_at = started_at or now_iso()
        self._t0 = time.perf_counter()
        self.steps: list[dict] = []
        self.incidents: list[dict] = []
        self.context: list[str] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.final_output = None
        self.status = "ok"
        self.blocked = False

    # ---- called by the agent while it works ----
    def log_step(self, kind, name, input_, output, latency_ms=0.0):
        self.steps.append(dict(step_id=new_id(), run_id=self.run_id, idx=len(self.steps),
                               kind=kind, name=name, input=db.to_json(input_),
                               output=db.to_json(output), latency_ms=latency_ms))

    def add_tokens(self, prompt_tokens, completion_tokens):
        self.prompt_tokens += prompt_tokens or 0
        self.completion_tokens += completion_tokens or 0

    def add_context(self, docs):
        self.context.extend(docs if isinstance(docs, list) else [str(docs)])

    def add_incident(self, severity, rule, message):
        self.incidents.append(dict(incident_id=new_id(), run_id=self.run_id,
                                   agent_id=self.agent_id, severity=severity, rule=rule,
                                   message=message, created_at=self.started_at, status="open"))

    def finish(self, output, status="ok", blocked=False):
        self.final_output = output
        self.status = status
        self.blocked = blocked

    # ---- persistence ----
    def save(self):
        latency = (time.perf_counter() - self._t0) * 1000
        db.insert("runs", dict(
            run_id=self.run_id, agent_id=self.agent_id, team=self.team, user_id=self.user_id,
            model=self.model, started_at=self.started_at, ended_at=now_iso(),
            latency_ms=latency, user_input=self.user_input, final_output=self.final_output,
            retrieved_context=db.to_json(self.context),
            prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens,
            cost_usd=estimate_cost(self.model, self.prompt_tokens, self.completion_tokens),
            guardrails_on=int(self.guardrails_on), blocked=int(self.blocked),
            status=self.status, source=self.source))
        for s in self.steps:
            db.insert("steps", s)
        for i in self.incidents:
            db.insert("incidents", i)


@contextmanager
def trace_run(agent_id, user_input, team="unknown", user_id="anon", model="unknown",
              guardrails_on=True, started_at=None, source="live"):
    tr = RunTrace(agent_id, team, user_id, user_input, model, guardrails_on, started_at, source)
    try:
        yield tr
    except Exception as e:  # an agent crash is also something governance must see
        tr.finish(f"ERROR: {e}", status="error")
        tr.add_incident("medium", "agent_error", str(e))
        raise
    finally:
        tr.save()
