"""Evaluate the NetOps anomaly detector on the network data and print resume-ready numbers.

    python scripts/eval_anomaly.py

How it works (this is what you explain in interviews):
1. Split every cell's hourly series by time: the first 70% is history, the last 30% is the test period.
2. Real data has no "anomaly" labels, so we inject known faults into the test period:
   spikes (traffic x3-5), drops (traffic x0.05-0.3) and outages (zero traffic for 3 hours).
3. Two detectors try to find them:
   A. Seasonal baseline: per cell, hour of day and weekday/weekend median + MAD -> robust z-score.
   B. Isolation Forest on [log traffic, log expected, residual, hour (sin/cos), weekend].
4. Precision = share of flagged hours that really were injected faults.
   Recall    = share of injected faults that were flagged.
Real traffic also has genuine unusual hours, which count against precision here,
so the numbers are conservative.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support

import _path  # noqa: F401
from agentwatch.config import ROOT
from demo_agents import network_data as nd


def inject(test: pd.DataFrame, metric: str, rate: float, rng) -> tuple[pd.DataFrame, np.ndarray]:
    t = test.copy().reset_index(drop=True)
    label = np.zeros(len(t), dtype=int)
    for _, idx in t.groupby("cell_id").groups.items():
        idx = np.array(sorted(idx))
        n = max(1, int(rate * len(idx)))
        for pos in rng.choice(idx[:-3], size=n, replace=False):
            kind = rng.choice(["spike", "drop", "outage"])
            if kind == "spike":
                t.loc[pos, metric] *= rng.uniform(3, 5)
                label[pos] = 1
            elif kind == "drop":
                t.loc[pos, metric] *= rng.uniform(0.05, 0.3)
                label[pos] = 1
            else:
                t.loc[pos:pos + 2, metric] = 0.0
                label[pos:pos + 3] = 1
    return t, label


def features(scored: pd.DataFrame, metric: str) -> np.ndarray:
    v, e = np.log1p(scored[metric].clip(lower=0)), np.log1p(scored["expected"].fillna(0).clip(lower=0))
    h = scored["hour"]
    return np.column_stack([v, e, v - e, np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                            scored["weekend"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="internet", choices=nd.METRICS)
    ap.add_argument("--rate", type=float, default=0.02, help="share of test hours to corrupt")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = nd.load()
    print(f"Data: {nd.source()} | {df.cell_id.nunique()} cells | {df.ts.min():%d %b %Y} -> {df.ts.max():%d %b %Y}")
    if "synthetic" in nd.source():
        print("!! Synthetic data: run scripts/prepare_milan.py first. These numbers are NOT for your resume.\n")

    if (df.ts.max() - df.ts.min()).days < 6:
        raise SystemExit("Need at least 7 days of data. Download more daily files and rerun prepare_milan.py.")
    cutoff = df.ts.min() + (df.ts.max() - df.ts.min()) * 0.7
    train, test = df[df.ts <= cutoff], df[df.ts > cutoff]
    test_inj, y = inject(test, a.metric, a.rate, rng)
    base = nd.fit_baseline(train, a.metric)

    # A. seasonal baseline
    scored_test = nd.zscores(test_inj, base, a.metric)
    pred_a = (scored_test.z.abs() > nd.Z_THRESHOLD).astype(int).values

    # B. Isolation Forest, trained on history only
    scored_train = nd.zscores(train, base, a.metric)
    iforest = IsolationForest(n_estimators=200, contamination=0.01, random_state=a.seed)
    iforest.fit(features(scored_train, a.metric))
    pred_b = (iforest.predict(features(scored_test, a.metric)) == -1).astype(int)

    rows = {}
    for name, pred in [("Seasonal baseline (robust z-score)", pred_a), ("Isolation Forest", pred_b)]:
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        rows[name] = {"precision": p, "recall": r, "f1": f}

    print(f"Test period: {len(y):,} cell-hours, {y.sum():,} with injected faults ({a.metric})\n")
    print(f"{'Detector':38s} {'Precision':>9s} {'Recall':>8s} {'F1':>6s}")
    for name, m in rows.items():
        print(f"{name:38s} {m['precision']:9.1%} {m['recall']:8.1%} {m['f1']:6.2f}")

    best = max(rows, key=lambda k: rows[k]["f1"])
    other = [k for k in rows if k != best][0]
    print("\nFor your resume:")
    print(f"  N (cells) = {df.cell_id.nunique()}")
    print(f"  X (precision) = {rows[best]['precision'] * 100:.0f}   Y (recall) = {rows[best]['recall'] * 100:.0f}"
          f"   <- {best}")
    print(f"  ({other}: precision {rows[other]['precision']:.0%}, recall {rows[other]['recall']:.0%})")
    (ROOT / "data" / "anomaly_eval.json").write_text(json.dumps(
        {"source": nd.source(), "cells": int(df.cell_id.nunique()), "metric": a.metric,
         "injected": int(y.sum()), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
