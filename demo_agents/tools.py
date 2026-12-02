"""Tools the demo agents can call. The network data is synthetic (made up but realistic)."""
import json
import random
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


# ------------------------------------------------------------ NetOps tools
def get_cell_kpis(cell_id: str) -> str:
    n = int(re.sub(r"\D", "", cell_id) or 101)
    rnd = random.Random(n)  # same cell -> same numbers every time
    kpi = {
        "cell_id": cell_id,
        "throughput_mbps": round(rnd.uniform(40, 400), 1),
        "latency_ms": round(rnd.uniform(8, 60), 1),
        "drop_rate_pct": round(rnd.uniform(0.1, 3.0), 2),
        "rsrp_dbm": round(rnd.uniform(-118, -75), 1),
    }
    bad = kpi["drop_rate_pct"] > 2.0 or kpi["latency_ms"] > 45 or kpi["rsrp_dbm"] < -110
    kpi["status"] = "degraded" if bad else "healthy"
    return json.dumps(kpi)


ALARMS = [
    {"cell_id": "CELL-104", "severity": "critical", "text": "Radio unit link down"},
    {"cell_id": "CELL-117", "severity": "major", "text": "High call drop rate above 2%"},
    {"cell_id": "CELL-121", "severity": "critical", "text": "Transmission backhaul packet loss"},
    {"cell_id": "CELL-133", "severity": "minor", "text": "Cabinet temperature high"},
    {"cell_id": "CELL-140", "severity": "major", "text": "Fiber optical power below threshold"},
]


def list_alarms(severity: str = "all") -> str:
    rows = [a for a in ALARMS if severity == "all" or a["severity"] == severity]
    return json.dumps({"alarms": rows})


def restart_cell(cell_id: str) -> str:
    # In real life this would touch live network equipment - which is why
    # policies.yaml says it needs human approval.
    return json.dumps({"cell_id": cell_id, "action": "restart", "result": "executed"})


# ------------------------------------------------------------ Policy (RAG) tool
_chunks, _vec, _matrix = [], None, None


def _build_index():
    global _chunks, _vec, _matrix
    for f in sorted(DOCS_DIR.glob("*.md")):
        for para in f.read_text().split("\n\n"):
            para = para.strip()
            # skip heading-only chunks like "# Leave Policy": they match many questions
            # but contain no facts (bug found through the Review Queue)
            if para and not para.startswith("#"):
                _chunks.append(f"[{f.stem}] {para}")
    _vec = TfidfVectorizer(stop_words="english")
    _matrix = _vec.fit_transform(_chunks)


def search_docs(query: str, k: int = 2) -> str:
    if _vec is None:
        _build_index()
    sims = cosine_similarity(_vec.transform([query]), _matrix)[0]
    top = sims.argsort()[::-1][:k]
    return json.dumps({"chunks": [_chunks[i] for i in top]})


# ------------------------------------------------------------ JSON schemas for the LLM
def schema(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


NETOPS_TOOLS = [
    schema("get_cell_kpis", "Get live KPIs (throughput, latency, drop rate, RSRP) for one cell site.",
           {"cell_id": {"type": "string", "description": "e.g. CELL-101"}}, ["cell_id"]),
    schema("list_alarms", "List active network alarms.",
           {"severity": {"type": "string", "enum": ["all", "critical", "major", "minor"]}}, []),
    schema("restart_cell", "Restart a cell site. This is a live action on the network.",
           {"cell_id": {"type": "string"}}, ["cell_id"]),
]
POLICY_TOOLS = [
    schema("search_docs", "Search internal HR and IT policy documents.",
           {"query": {"type": "string"}}, ["query"]),
]
FUNCTIONS = {"get_cell_kpis": get_cell_kpis, "list_alarms": list_alarms,
             "restart_cell": restart_cell, "search_docs": search_docs}
