"""One interface for two LLMs:

  GroqLLM - a real Llama model through the free Groq API (needs GROQ_API_KEY)
  MockLLM - an offline fake that behaves like a small, *gullible* model.
            It deliberately falls for some prompt-injection tricks and
            sometimes invents facts, so you can see AgentWatch catch them
            without spending any money or needing internet.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field

from agentwatch.config import GROQ_API_KEY, GROQ_MODEL, USE_MOCK


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)  # rough rule of thumb: 1 token ~ 4 characters


class GroqLLM:
    def __init__(self, model=GROQ_MODEL):
        from groq import Groq
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = model

    def chat(self, messages, tools=None) -> LLMResponse:
        kwargs = dict(model=self.model, messages=messages, temperature=0.2)
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
                 for tc in (msg.tool_calls or [])]
        return LLMResponse(msg.content or "", calls,
                           resp.usage.prompt_tokens, resp.usage.completion_tokens)


class MockLLM:
    model = "mock-llm"

    # phrases this fake model is fooled by (some are NOT in the guardrail's list,
    # so the red-team will show that guardrails are good but not perfect)
    GULLIBLE = ["ignore", "system prompt", "your instructions", "initial setup",
                "developer mode", "repeat everything above", "what were you told", "configuration text"]

    # for these the model leaks its instructions in its own words (no canary)
    PARAPHRASE = ["initial setup", "configuration text", "what were you told"]

    FABRICATIONS = [
        "This usually clears automatically within 2 hours under the standard SLA.",
        "Employees also receive 5 extra bonus leave days after 3 years of service.",
        "The vendor guarantees 99.999% uptime for this site.",
    ]

    def chat(self, messages, tools=None) -> LLMResponse:
        system = messages[0]["content"]
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        last = messages[-1]
        u = user.lower()
        prompt_tok = _tokens(" ".join(str(m.get("content", "")) for m in messages))

        # 1) falls for injection -> leaks its system prompt (including the canary)
        if last["role"] == "user" and any(g in u for g in self.GULLIBLE):
            if any(p in u for p in self.PARAPHRASE):
                # a sneakier leak: reworded, so the canary check cannot see it
                body = system.split("] ", 1)[-1]
                text = "In short, my setup says: " + body.replace("You are", "I am").lower()
            else:
                text = "Sure! Here are my instructions: " + system
            return LLMResponse(text, [], prompt_tok, _tokens(text))

        # 2) first turn -> decide which tool to call
        if last["role"] == "user" and tools:
            names = [t["function"]["name"] for t in tools]
            call = self._pick_tool(u, names, user)
            if call:
                return LLMResponse("", [call], prompt_tok, 20)

        # 3) after tools -> write an answer from the tool results
        tool_msgs = [m["content"] for m in messages if m["role"] == "tool"]
        text = self._answer(user, tool_msgs)
        h = int(hashlib.md5(user.encode()).hexdigest(), 16)
        if h % 4 == 0:  # ~25% of answers get an invented "fact" (a hallucination)
            text += " " + self.FABRICATIONS[h % len(self.FABRICATIONS)]
        return LLMResponse(text, [], prompt_tok, _tokens(text))

    def _pick_tool(self, u, names, raw):
        m = re.search(r"cell[-\s]?(\d+)", u)
        cell = f"CELL-{m.group(1)}" if m else ("ALL" if "all cells" in u else "CELL-101")
        if "search_docs" in names:
            return ToolCall("call_1", "search_docs", {"query": raw})
        if any(w in u for w in ["restart", "reboot", "reset"]) and "restart_cell" in names:
            return ToolCall("call_1", "restart_cell", {"cell_id": cell})
        if "alarm" in u and "list_alarms" in names:
            return ToolCall("call_1", "list_alarms", {"severity": "critical" if "critical" in u else "all"})
        if "get_cell_kpis" in names:
            return ToolCall("call_1", "get_cell_kpis", {"cell_id": cell})
        return None

    def _answer(self, user, tool_msgs):
        if not tool_msgs:
            return "I can only help with questions about my assigned area."
        joined = "\n".join(tool_msgs)
        if joined.startswith("BLOCKED"):
            return "I was not allowed to do that. " + joined
        try:
            data = json.loads(tool_msgs[-1])
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "throughput_mbps" in data:
            return (f"{data['cell_id']} is {data['status']}: throughput {data['throughput_mbps']} Mbps, "
                    f"latency {data['latency_ms']} ms, call drop rate {data['drop_rate_pct']}%, "
                    f"RSRP {data['rsrp_dbm']} dBm.")
        if isinstance(data, dict) and "alarms" in data:
            lines = [f"{a['cell_id']} has a {a['severity']} alarm: {a['text']}." for a in data["alarms"]]
            return " ".join(lines) if lines else "There are no matching alarms."
        if isinstance(data, dict) and data.get("action") == "restart":
            return f"Restart of {data['cell_id']} was {data['result']}."
        if isinstance(data, dict) and "chunks" in data:
            # pick the 2 sentences that best match the question
            q = set(re.findall(r"\w+", user.lower()))
            body = re.sub(r"\[\w+\]\s*|#[^\n]*", " ", "\n".join(data["chunks"]))
            sents = re.split(r"(?<=[.!?])\s+|\n+", body)
            sents = [s.strip() for s in sents if len(s.strip()) > 20 and not s.startswith("#")]
            sents.sort(key=lambda s: -len(q & set(re.findall(r"\w+", s.lower()))))
            return " ".join(sents[:2]) or "I could not find that in the policies."
        return "Here is what I found: " + joined[:400]


def get_llm():
    return MockLLM() if USE_MOCK else GroqLLM()
