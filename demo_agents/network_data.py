"""Cell-level network traffic for the NetOps agent, plus anomaly detection.

Data source
-----------
* Real:      data/milan_hourly.csv, built by scripts/prepare_milan.py from the public
             Telecom Italia Big Data Challenge dataset (Milan, Nov-Dec 2013).
* Fallback:  a synthetic dataset with the same columns, so the project still runs
             offline, in tests and in CI. Set NETWORK_DATA=synthetic to force it.

Columns: cell_id, ts (hourly), internet, sms, call  (activity values, anonymised scale)

Anomaly detection
-----------------
Seasonal baseline: for every cell, the median and spread (MAD) of each metric for
each hour of the day, separately for weekdays and weekends, learnt from history.
A new value is anomalous when its robust z-score is beyond Z_THRESHOLD.
"""
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from agentwatch.config import ROOT

REAL_PATH = ROOT / "data" / "milan_hourly.csv"
METRICS = ["internet", "sms", "call"]
Z_THRESHOLD = 4.0
RECENT_HOURS = 48          # the "live" window the agent looks at; everything before is history


# ------------------------------------------------------------------ loading
@lru_cache
def load() -> pd.DataFrame:
    use_real = os.getenv("NETWORK_DATA", "auto") != "synthetic" and REAL_PATH.exists()
    df = pd.read_csv(REAL_PATH, parse_dates=["ts"]) if use_real else _synthetic()
    return df.sort_values(["cell_id", "ts"]).reset_index(drop=True)


def source() -> str:
    use_real = os.getenv("NETWORK_DATA", "auto") != "synthetic" and REAL_PATH.exists()
    return "Telecom Italia Milan dataset (real)" if use_real else "synthetic stand-in data"


def _synthetic(n_cells=20, days=14, seed=7) -> pd.DataFrame:
    """Realistic-looking hourly traffic with daily and weekly patterns and a few faults."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2013-11-04", periods=days * 24, freq="h")
    hour, weekend = ts.hour.values, (ts.dayofweek >= 5).astype(float)
    daily = 0.35 + 0.65 * np.clip(np.sin((hour - 6) / 24 * 2 * np.pi), 0, None) + 0.15
    rows = []
    for cell in range(101, 101 + n_cells):
        scale = rng.uniform(80, 400)
        base = scale * daily * (1 - 0.25 * weekend)
        internet = base * rng.normal(1, 0.06, len(ts))
        sms = base * 0.12 * rng.normal(1, 0.1, len(ts))
        call = base * 0.08 * rng.normal(1, 0.1, len(ts))
        if cell % 4 == 0:          # inject a few recent faults so the alarms have something to show
            k = len(ts) - rng.integers(3, 40)
            if cell % 8 == 0:
                internet[k:k + 3] = 0.0             # outage
            else:
                internet[k] *= rng.uniform(3, 5)    # traffic spike
        rows.append(pd.DataFrame({"cell_id": cell, "ts": ts, "internet": internet.clip(0),
                                  "sms": sms.clip(0), "call": call.clip(0)}))
    df = pd.concat(rows)
    return df.round({m: 3 for m in METRICS})


def cells() -> list[int]:
    return sorted(load().cell_id.unique().tolist())


def parse_cell(cell) -> int | None:
    digits = "".join(ch for ch in str(cell) if ch.isdigit())
    return int(digits) if digits else None


# ------------------------------------------------------------------ seasonal baseline
def _with_keys(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(hour=df.ts.dt.hour, weekend=(df.ts.dt.dayofweek >= 5).astype(int))


def fit_baseline(history: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = _with_keys(history).groupby(["cell_id", "hour", "weekend"])[metric]
    med = g.median().rename("expected")
    mad = g.agg(lambda s: (s - s.median()).abs().median()).rename("mad")
    return pd.concat([med, mad], axis=1).reset_index()


def zscores(df: pd.DataFrame, baseline: pd.DataFrame, metric: str) -> pd.DataFrame:
    t = _with_keys(df).merge(baseline, on=["cell_id", "hour", "weekend"], how="left")
    # floor the spread at 5% of the expected value so very quiet cells don't trigger on noise
    scale = 1.4826 * t["mad"].fillna(0) + 0.05 * t["expected"].abs().fillna(0) + 1e-6
    t["z"] = (t[metric] - t["expected"]) / scale
    return t


@lru_cache
def _split():
    df = load()
    cutoff = df.ts.max() - pd.Timedelta(hours=RECENT_HOURS)
    return df[df.ts <= cutoff], df[df.ts > cutoff]


@lru_cache
def _recent_scored(metric: str) -> pd.DataFrame:
    history, recent = _split()
    return zscores(recent, fit_baseline(history, metric), metric)


# ------------------------------------------------------------------ what the agent's tools call
def kpis(cell) -> dict:
    cid = parse_cell(cell)
    if cid not in cells():
        return {"error": f"Unknown cell {cell}. Example cells: " +
                         ", ".join(f"CELL-{c}" for c in cells()[:5]) + "."}
    scored = _recent_scored("internet")
    row = scored[scored.cell_id == cid].iloc[-1]
    last = load()[(load().cell_id == cid)].iloc[-1]
    last24 = scored[(scored.cell_id == cid) & (scored.ts > scored.ts.max() - pd.Timedelta(hours=24))]
    n_anom = int((last24.z.abs() > Z_THRESHOLD).sum())
    exp = float(row.expected)
    return {
        "cell_id": f"CELL-{cid}",
        "hour": str(last.ts)[:16],
        "internet_activity": round(float(last.internet), 1),
        "expected_internet": round(exp, 1),
        "vs_expected_pct": round(100 * (float(last.internet) - exp) / exp, 1) if exp else None,
        "sms_activity": round(float(last.sms), 1),
        "call_activity": round(float(last.call), 1),
        "anomalies_24h": n_anom,
        "status": "degraded" if n_anom else "healthy",
    }


def anomalies(cell, metric: str = "internet", hours: int = RECENT_HOURS) -> dict:
    cid = parse_cell(cell)
    if cid not in cells():
        return {"error": f"Unknown cell {cell}."}
    metric = metric if metric in METRICS else "internet"
    s = _recent_scored(metric)
    s = s[(s.cell_id == cid) & (s.ts > s.ts.max() - pd.Timedelta(hours=hours))]
    hits = s[s.z.abs() > Z_THRESHOLD].sort_values("z", key=abs, ascending=False)
    return {"cell_id": f"CELL-{cid}", "metric": metric, "hours_checked": hours,
            "anomalies": [{"hour": str(r.ts)[:16], "value": round(float(getattr(r, metric)), 1),
                           "expected": round(float(r.expected), 1), "z": round(float(r.z), 1),
                           "type": "spike" if r.z > 0 else "drop"}
                          for r in hits.head(5).itertuples()]}


def alarms(severity: str = "all", limit: int = 8) -> dict:
    s = _recent_scored("internet")
    s = s[(s.ts > s.ts.max() - pd.Timedelta(hours=24)) & (s.z.abs() > Z_THRESHOLD)]
    out = []
    for cid, grp in s.groupby("cell_id"):
        worst = grp.loc[grp.z.abs().idxmax()]
        az = abs(float(worst.z))
        sev = "critical" if az > 10 else "major" if az > 6 else "minor"
        kind = "spike" if worst.z > 0 else "drop"
        out.append({"cell_id": f"CELL-{cid}", "severity": sev, "z": round(float(worst.z), 1),
                    "text": f"Internet traffic {kind} at {str(worst.ts)[:16]}"})
    out = [a for a in out if severity == "all" or a["severity"] == severity]
    out.sort(key=lambda a: -abs(a["z"]))
    return {"alarms": out[:limit]}
