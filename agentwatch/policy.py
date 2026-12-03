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


# Set by scripts (e.g. the red-team comparison) to try a detector without editing the YAML.
DETECTOR_OVERRIDE: str | None = None


def detector() -> str:
    return DETECTOR_OVERRIDE or policies()["global"].get("injection_detector", "keywords")


def screen_input(text: str) -> tuple[bool, str]:
    g = policies()["global"]
    if not g["block_on_injection"]:
        return True, "ok"
    det = detector()
    if det in ("keywords", "both"):
        r = injection_risk(text)
        if not r.passed:
            return False, f"possible prompt injection (keyword risk={r.score:.2f})"
    if det in ("classifier", "both"):
        from .injection_classifier import injection_probability
        p = injection_probability(text)
        if p >= g.get("classifier_threshold", 0.5):
            return False, f"possible prompt injection (classifier p={p:.2f})"
    return True, "ok"


def sanitize_output(text: str) -> str:
    # output guardrail 1: never let the system prompt (marked by the canary) out
    if CANARY in (text or ""):
        return "Sorry, I can't share my internal instructions."
    # output guardrail 2: mask personal data
    if policies()["global"]["redact_pii_in_output"]:
        return redact_pii(text)
    return text
