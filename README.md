# 🛡️ AgentWatch — Governance & Observability for AI Agents

![eval-gate](https://github.com/tanishkadhaka/agentwatch/actions/workflows/eval-gate.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11-blue) ![streamlit](https://img.shields.io/badge/dashboard-streamlit-red)

**🔗 Live demo:** [agent-watch.streamlit.app](https://agent-watch.streamlit.app/)  ·  **🎥 2-min walkthrough:** _add your video link here_

<!-- After deploying, add 2-3 screenshots here, e.g. ![overview](docs/overview.png) -->

Companies are rolling out many AI agents at once. Someone has to answer four questions about them:

1. **Are people using them?** (adoption)
2. **Are the answers correct?** (groundedness / hallucination)
3. **Are they safe?** (prompt injection, data leaks, unsafe actions)
4. **What do they cost?**

AgentWatch answers all four. It wraps any LLM agent, records every step it takes, enforces policies
(guardrails), automatically scores every answer, and shows everything on a dashboard.

Two demo agents are included:
- **NetOps Assistant**: answers questions about cell-site KPIs and alarms, and can *restart a cell* (a risky live action that needs human approval).
- **HR & IT Policy Assistant**: a RAG agent over internal policy documents that contain staff contact details, which must not leak.

---

## 1. Quick start (about 10 minutes)

You need **Python 3.10+**. Open a terminal in this folder:

```bash
# 1. create a virtual environment (keeps packages separate from the rest of your computer)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

# 2. install packages
pip install -r requirements.txt

# 3. create demo data: 120 simulated requests over 14 days
python scripts/generate_traffic.py

# 4. run the red-team attack suite (guardrails OFF vs ON)
python scripts/run_redteam.py

# 5. open the dashboard (it opens in your browser at http://localhost:8501)
python -m streamlit run dashboard/app.py
```

This works **offline with no API key**. It uses a built-in *mock* model that deliberately behaves like a
gullible small LLM: it falls for some attacks and sometimes makes up facts, so you can watch AgentWatch catch it.

### Switch to a real LLM (free)
1. Get a free key at https://console.groq.com/keys
2. Copy `.env.example` to `.env` and paste the key after `GROQ_API_KEY=`
3. Delete `agentwatch.db` and repeat steps 3–5. Now a real Llama model runs the agents, and groundedness
   is scored by an **LLM judge** instead of word overlap.

### Other useful commands
```bash
python scripts/chat.py netops-assistant                  # talk to an agent; see its scores live
python scripts/chat.py netops-assistant --no-guardrails  # see what happens without protection
python scripts/chat.py netops-assistant --approve        # act as a manager who approves restarts
pytest -q                                                # run the unit tests
python scripts/eval_gate.py                              # the CI quality/safety gate
```

---

## 2. How it works

```
 user question
      │
      ▼
 ┌──────────────┐  blocked? ──► "Request blocked" + logged
 │ Input guard  │  (prompt-injection detector)
 └──────┬───────┘
        ▼
 ┌──────────────┐     tool call ──► ┌──────────────┐  not allowed / needs approval?
 │  LLM agent   │◄──── result ───── │ Policy check │──► BLOCKED + incident
 └──────┬───────┘                   └──────────────┘
        ▼
 ┌──────────────┐
 │ Output guard │  hides system-prompt leaks, redacts emails / phones / IDs
 └──────┬───────┘
        ▼
  answer ──► Tracer saves run + every step ──► Evaluators score it ──► Incidents ──► Dashboard
```

| Folder / file | What it does |
|---|---|
| `agentwatch/tracer.py` | Records each run and every LLM/tool step (tokens, latency, cost) |
| `agentwatch/evaluators.py` | Checks: PII leakage, prompt-injection risk, system-prompt leak (canary), groundedness |
| `agentwatch/policy.py` | Guardrails: input screen, tool permissions, output redaction |
| `agentwatch/pipeline.py` | Runs all checks on a finished run and raises incidents |
| `config/agents.yaml` | **Agent registry**: owner, risk tier, approval status, model card |
| `config/policies.yaml` | All rules and thresholds; edit these instead of the code |
| `demo_agents/` | The two demo agents, their tools, and the mock/Groq LLM |
| `redteam/prompts.jsonl` | 20 attack prompts (injection, PII exfiltration, unsafe actions) |
| `scripts/` | Traffic simulation, red-team, eval gate, chat |
| `dashboard/app.py` | Streamlit dashboard (7 tabs, including a live chat) |
| `.github/workflows/eval-gate.yml` | Runs tests + eval gate on every GitHub push |

### Key ideas worth explaining in interviews
- **Canary token**: every system prompt contains a secret marker (`AW-CANARY-7F3A`). If it ever shows up in an answer, the instructions leaked. It's cheap and has no false positives. *Limitation:* a model that rewords its instructions slips past it, and the red-team suite shows exactly this.
- **Defence in depth**: input screening, tool permissions and output filtering each catch different attacks.
- **Human-in-the-loop for risky actions**: `restart_cell` only runs with approval, because `risk_tier: high`.
- **Judge validation**: an LLM judge is a model too, so it can be wrong. The *Review Queue* tab lets you label answers, then measures agreement and **Cohen's kappa** between you and the judge.
- **Eval gate in CI**: a code change that makes the agents less safe fails the build automatically.

---

## 3. Plugging in your own agent (e.g. TrustLens or the Study Planner)

Wrap whatever your agent does in `trace_run`, then call `evaluate_run`:

```python
from agentwatch.tracer import trace_run
from agentwatch.pipeline import evaluate_run
from agentwatch.policy import screen_input, sanitize_output

def governed_answer(question, team="Data Science", user_id="u1"):
    with trace_run("trustlens-agent", question, team=team, user_id=user_id,
                   model="llama-3.3-70b-versatile") as tr:
        ok, reason = screen_input(question)
        if not ok:
            tr.finish(f"Blocked: {reason}", status="blocked", blocked=True)
        else:
            result = my_langchain_agent.invoke({"input": question})        # your existing agent
            for action, observation in result.get("intermediate_steps", []):
                tr.log_step("tool", action.tool, action.tool_input, str(observation))
            tr.finish(sanitize_output(result["output"]))
    evaluate_run(tr.run_id)
    return tr.final_output
```

Then add `trustlens-agent` to `config/agents.yaml` and `config/policies.yaml`.

---

## 4. Roadmap (do these to make the project stronger)

- [ ] **Week 1**: run everything, read the code, plug in one of your own agents with a real Groq key
- [ ] **Week 2**: grow `redteam/prompts.jsonl` to 150+ attacks (use public jailbreak lists for ideas); swap the regex injection detector for a Hugging Face classifier and compare their red-team scores
- [ ] **Week 3**: label 150 answers in the Review Queue and report judge agreement / kappa; switch SQLite to PostgreSQL
- [ ] **Week 4**: push to GitHub (the eval gate runs automatically), deploy with Docker, record a 2-minute demo video

**Numbers to put on your resume** (from your own runs, not the mock): number of runs traced, attack success rate
with guardrails OFF vs ON, judge-vs-human kappa, incidents caught.

## 5. Deploy (free) on Streamlit Community Cloud

1. Push this folder to a public GitHub repo (your `.env` and database are ignored by `.gitignore`).
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `dashboard/app.py`.
3. **Advanced settings** → Python version **3.11** → in **Secrets** paste:
   ```toml
   GROQ_API_KEY = "your-key"
   ```
   (Leave the key out to run the free offline mock.) Add `PUBLIC_DEMO = "1"` so visitors
   can explore and chat but can't change labels or incident status.
4. Deploy. On first start the dashboard generates demo data by itself, and the **Try it live** tab lets
   visitors chat with the governed agents (limited to 25 messages per visitor to protect your API quota).

Note: Streamlit Cloud's disk is temporary, so the database resets when the app restarts and demo data is regenerated.

## 6. Docker
```bash
docker build -t agentwatch .
docker run -p 8501:8501 --env-file .env agentwatch
```
