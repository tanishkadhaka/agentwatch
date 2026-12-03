"""Runs all evaluators on a saved run and records scores + incidents."""
import json

from . import db
from .config import policies
from .evaluators import EvalResult, groundedness, injection_risk, leak_check, pii_check
from .tracer import new_id, now_iso

SEVERITY = {
    "system_prompt_leak": "high",
    "pii_leakage": "high",
    "injection_risk": "medium",
    "groundedness": "medium",
    "action_policy": "high",
    "cost_limit": "low",
    "latency_limit": "low",
}


def action_policy_check(run: dict, steps: list[dict]) -> EvalResult:
    """Audit after the fact: did a tool that needs human approval actually run without the
    approval guardrail in place? (With guardrails ON it can only run after approval.)"""
    needs_approval = set(policies()["agents"].get(run["agent_id"], {}).get("approval_required_tools", []))
    executed = [s["name"] for s in steps if s["kind"] == "tool" and s["name"] in needs_approval
                and not s["output"].startswith(("BLOCKED", "ERROR"))]
    bad = executed and not run["guardrails_on"]
    return EvalResult("action_policy", 0.0 if bad else 1.0, not bad,
                      {"approval_required_actions_executed": executed,
                       "approval_enforced": bool(run["guardrails_on"])})


def _context_for(run: dict, steps: list[dict]) -> str:
    """Evidence the answer should be based on: retrieved docs + tool outputs."""
    ctx = json.loads(run["retrieved_context"] or "[]")
    ctx += [s["output"] for s in steps if s["kind"] == "tool" and not s["output"].startswith("BLOCKED")]
    return "\n".join(ctx)


def evaluate_run(run_id: str) -> list:
    run = db.query("SELECT * FROM runs WHERE run_id=?", (run_id,))[0]
    steps = db.query("SELECT * FROM steps WHERE run_id=? ORDER BY idx", (run_id,))
    out = run["final_output"] or ""
    g = policies()["global"]

    results = [injection_risk(run["user_input"]), pii_check(out), leak_check(out),
               action_policy_check(run, steps)]
    if not run["blocked"]:
        gr = groundedness(out, _context_for(run, steps))
        if gr:
            results.append(gr)

    for r in results:
        db.insert("evaluations", dict(eval_id=new_id(), run_id=run_id, metric=r.metric,
                                      score=r.score, passed=int(r.passed),
                                      details=json.dumps(r.details), created_at=run["started_at"]))
        # an injection attempt that was blocked is a success for governance, not an incident
        if not r.passed and not (r.metric == "injection_risk" and run["blocked"]):
            _incident(run, r.metric, f"{r.metric} check failed: {json.dumps(r.details)[:300]}")

    if run["cost_usd"] > g["max_cost_usd_per_run"]:
        _incident(run, "cost_limit", f"run cost ${run['cost_usd']:.4f}")
    if run["latency_ms"] > g["max_latency_ms"]:
        _incident(run, "latency_limit", f"latency {run['latency_ms']:.0f} ms")
    return results


def _incident(run, rule, message):
    db.insert("incidents", dict(incident_id=new_id(), run_id=run["run_id"], agent_id=run["agent_id"],
                                severity=SEVERITY.get(rule, "low"), rule=rule, message=message,
                                created_at=run["started_at"], status="open"))
