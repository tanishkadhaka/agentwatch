"""Turn the raw Telecom Italia Milan files into one small hourly file for AgentWatch.

1. Download daily files ("sms-call-internet-mi-2013-11-DD.txt") from Harvard Dataverse:
   dataset "Telecommunications - SMS, Call, Internet - MI", https://doi.org/10.7910/DVN/EGZHFV
2. Put them in one folder (zip files are fine too), then run:

    python scripts/prepare_milan.py ~/Downloads/milan --cells 100

Output: data/milan_hourly.csv  (the N busiest grid cells, hourly, about 1-2 MB)
Raw rows are tab-separated: CellID, datetime (ms), countrycode, smsin, smsout, callin, callout, internet
(a header row, comma separators or the Kaggle copy of the data are detected automatically).
"""
import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from agentwatch.config import ROOT

RAW_COLS = ["cell_id", "ts", "countrycode", "smsin", "smsout", "callin", "callout", "internet"]
ALIASES = {"cellid": "cell_id", "squareid": "cell_id", "square_id": "cell_id", "gridid": "cell_id",
           "datetime": "ts", "timeinterval": "ts", "time_interval": "ts", "time": "ts",
           "smsin": "smsin", "smsout": "smsout", "callin": "callin", "callout": "callout",
           "internet": "internet", "countrycode": "countrycode"}


def _norm(name: str) -> str:
    key = name.strip().lower().replace("-", "").replace(" ", "")
    return ALIASES.get(key, ALIASES.get(key.replace("_", ""), key))


def _sources(folder: Path):
    """Yield (name, text-stream factory) for every data file, including files inside zips."""
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in {".txt", ".csv", ".tsv"}:
            yield f.name, lambda f=f: open(f, "r", encoding="utf-8", errors="ignore")
        elif f.suffix.lower() == ".zip":
            z = zipfile.ZipFile(f)
            for member in z.namelist():
                if member.lower().endswith((".txt", ".csv", ".tsv")):
                    yield member, lambda z=z, m=member: io.TextIOWrapper(z.open(m), encoding="utf-8",
                                                                         errors="ignore")


def _read_hourly(open_stream) -> pd.DataFrame:
    with open_stream() as fh:
        first = fh.readline()
    sep = "\t" if "\t" in first else ","
    first_field = first.split(sep)[0].strip().strip('"')
    has_header = not first_field.replace(".", "").isdigit()   # raw files start with a numeric CellID
    kwargs = dict(sep=sep, chunksize=1_000_000, low_memory=False)
    if not has_header:
        kwargs.update(header=None, names=RAW_COLS)
    parts = []
    with open_stream() as fh:
        for chunk in pd.read_csv(fh, **kwargs):
            chunk.columns = [_norm(c) for c in chunk.columns]
            chunk = chunk[[c for c in RAW_COLS if c in chunk.columns]].fillna(0)
            if pd.api.types.is_numeric_dtype(chunk["ts"]):     # epoch time (milliseconds in the raw files)
                mag = float(chunk["ts"].median())
                unit = "ns" if mag > 1e17 else "us" if mag > 1e14 else "ms" if mag > 1e11 else "s"
                ts = pd.to_datetime(chunk["ts"], unit=unit, utc=True).dt.tz_convert("Europe/Rome")
                chunk["ts"] = ts.dt.tz_localize(None)
            else:
                chunk["ts"] = pd.to_datetime(chunk["ts"])
            chunk["ts"] = chunk["ts"].dt.floor("h")
            chunk["sms"] = chunk.get("smsin", 0) + chunk.get("smsout", 0)
            chunk["call"] = chunk.get("callin", 0) + chunk.get("callout", 0)
            parts.append(chunk.groupby(["cell_id", "ts"], as_index=False)[["internet", "sms", "call"]].sum())
    return pd.concat(parts).groupby(["cell_id", "ts"], as_index=False).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with the downloaded daily files")
    ap.add_argument("--cells", type=int, default=100, help="keep the N busiest cells (default 100)")
    a = ap.parse_args()

    folder = Path(a.folder).expanduser()
    files = list(_sources(folder))
    if not files:
        raise SystemExit(f"No .txt/.csv/.zip files found in {folder}")
    print(f"Reading {len(files)} file(s) from {folder} ...")
    frames = []
    for name, opener in files:
        df = _read_hourly(opener)
        print(f"  {name}: {df.ts.min()} -> {df.ts.max()}, {df.cell_id.nunique():,} cells")
        frames.append(df)
    data = pd.concat(frames).groupby(["cell_id", "ts"], as_index=False).sum()

    busiest = data.groupby("cell_id").internet.sum().nlargest(a.cells).index
    data = data[data.cell_id.isin(busiest)].sort_values(["cell_id", "ts"])
    out = ROOT / "data" / "milan_hourly.csv"
    data.round({"internet": 3, "sms": 3, "call": 3}).to_csv(out, index=False)

    days = (data.ts.max() - data.ts.min()).days + 1
    print(f"\nSaved {out}")
    print(f"  cells: {data.cell_id.nunique()}  |  days: {days}  |  hours: {data.ts.nunique()}  "
          f"|  rows: {len(data):,}  |  size: {out.stat().st_size / 1e6:.1f} MB")
    if days < 7:
        print("  Warning: fewer than 7 days. Use at least 7 (14 is better) for weekday/weekend baselines.")
    print("\nNext: python scripts/eval_anomaly.py")


if __name__ == "__main__":
    main()
