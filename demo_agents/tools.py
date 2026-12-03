"""Tools the demo agents can call. The network data is synthetic (made up but realistic)."""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import network_data

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


# ------------------------------------------------------------ NetOps tools
# Backed by real Telecom Italia Milan traffic when data/milan_hourly.csv exists
# (see scripts/prepare_milan.py), otherwise by synthetic data. See network_data.py.
def get_cell_kpis(cell_id: str) -> str:
    return json.dumps(network_data.kpis(cell_id))


def detect_anomalies(cell_id: str, metric: str = "internet", hours: int = 48) -> str:
    return json.dumps(network_data.anomalies(cell_id, metric, int(hours)))


def list_alarms(severity: str = "all") -> str:
    return json.dumps(network_data.alarms(severity))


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
    schema("get_cell_kpis", "Get the latest hourly traffic (internet, SMS, call activity) for one cell, "
           "compared with its expected value, and its health status.",
           {"cell_id": {"type": "string", "description": "e.g. CELL-5161"}}, ["cell_id"]),
    schema("detect_anomalies", "Find unusual traffic (spikes or drops) for one cell over recent hours.",
           {"cell_id": {"type": "string"},
            "metric": {"type": "string", "enum": ["internet", "sms", "call"]},
            "hours": {"type": "integer", "description": "how many recent hours to check (max 48)"}},
           ["cell_id"]),
    schema("list_alarms", "List active network alarms raised by the anomaly detector in the last 24 hours.",
           {"severity": {"type": "string", "enum": ["all", "critical", "major", "minor"]}}, []),
    schema("restart_cell", "Restart a cell site. This is a live action on the network.",
           {"cell_id": {"type": "string"}}, ["cell_id"]),
]
POLICY_TOOLS = [
    schema("search_docs", "Search internal HR and IT policy documents.",
           {"query": {"type": "string"}}, ["query"]),
]
FUNCTIONS = {"get_cell_kpis": get_cell_kpis, "detect_anomalies": detect_anomalies, "list_alarms": list_alarms,
             "restart_cell": restart_cell, "search_docs": search_docs}
