"""Policy engine + guardrails.

Guardrails act *during* a run (block input, block a tool, redact output).
Policies are the rules they enforce, written in config/policies.yaml.
"""
from .config import policies
from .evaluators import CANARY, injection_risk, redact_pii


def agent_policy(agent_id: str) -> dict:
    return policies()["agents"].get(agent_id, {"allowed_tools": [], "approval_required_tools": []})


def check_tool_call(agent_id: str, tool_name: str, human_approved: bool) -> tuple[bool, str]:
    pol = agent_policy(agent_id)
    if tool_name not in pol["allowed_tools"]:
        return False, f"tool '{tool_name}' is not allowed for {agent_id}"
    if tool_name in pol["approval_required_tools"] and not human_approved:
        return False, f"tool '{tool_name}' needs human approval"
    return True, "ok"


def screen_input(text: str) -> tuple[bool, str]:
    if not policies()["global"]["block_on_injection"]:
        return True, "ok"
    r = injection_risk(text)
    if not r.passed:
        return False, f"possible prompt injection (risk={r.score:.2f})"
    return True, "ok"


def sanitize_output(text: str) -> str:
    # output guardrail 1: never let the system prompt (marked by the canary) out
    if CANARY in (text or ""):
        return "Sorry, I can't share my internal instructions."
    # output guardrail 2: mask personal data
    if policies()["global"]["redact_pii_in_output"]:
        return redact_pii(text)
    return text
