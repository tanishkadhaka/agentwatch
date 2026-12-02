"""Re-score groundedness for every saved run with the current judge rules,
keeping your human labels. Use it after changing the judge, then compare
kappa in the Review Queue (before vs after).

    python scripts/reevaluate.py
"""
import json

import _path  # noqa: F401
from agentwatch import db
from agentwatch.evaluators import groundedness
from agentwatch.pipeline import _context_for

changed = 0
for e in db.query("SELECT eval_id, run_id, passed FROM evaluations WHERE metric='groundedness'"):
    run = db.query("SELECT * FROM runs WHERE run_id=?", (e["run_id"],))[0]
    steps = db.query("SELECT * FROM steps WHERE run_id=? ORDER BY idx", (e["run_id"],))
    r = groundedness(run["final_output"] or "", _context_for(run, steps))
    if r is None:
        continue
    changed += int(r.passed) != e["passed"]
    with db.connect() as c:
        c.execute("UPDATE evaluations SET score=?, passed=?, details=? WHERE eval_id=?",
                  (r.score, int(r.passed), json.dumps(r.details), e["eval_id"]))
print(f"Re-scored groundedness. {changed} verdicts changed. Open the Review Queue to see the new kappa.")
