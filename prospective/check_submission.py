"""Local checks of a FluSight submission file against hub-config/tasks.json.

This mirrors the main hubValidations checks (the official R validator runs on
the pull request); it is a quick pre-check, not a replacement.
Usage: python check_submission.py --hub <hub path> --file <csv>
"""
import argparse
import json
import os
import re
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--hub", required=True)
ap.add_argument("--file", required=True)
a = ap.parse_args()

errors = []
fname = os.path.basename(a.file)
m = re.match(r"^(\d{4}-\d{2}-\d{2})-([A-Za-z0-9_+]+)-([A-Za-z0-9_+]+)\.csv$", fname)
if not m:
    sys.exit(f"bad file name {fname}: expected <YYYY-MM-DD>-<team_abbr>-<model_abbr>.csv")
ref = m.group(1)
if os.path.basename(os.path.dirname(a.file)) != f"{m.group(2)}-{m.group(3)}":
    errors.append("folder name must equal the model id in the file name")

tasks = json.load(open(os.path.join(a.hub, "hub-config", "tasks.json")))
rnd = tasks["rounds"][-1]
mt = [t for t in rnd["model_tasks"]
      if "wk inc flu hosp" in (t["task_ids"]["target"].get("required") or []) + (t["task_ids"]["target"].get("optional") or [])][0]
allowed = lambda k: set(map(str, (mt["task_ids"][k].get("required") or []) + (mt["task_ids"][k].get("optional") or [])))
qlev = mt["output_type"]["quantile"]["output_type_id"]["required"]

df = pd.read_csv(a.file, dtype=str)
cols = ["reference_date", "location", "horizon", "target", "target_end_date", "output_type", "output_type_id", "value"]
if list(df.columns) != cols:
    errors.append(f"columns {list(df.columns)} != {cols}")
if df.isna().any().any():
    errors.append("missing values")
if set(df.reference_date) != {ref}:
    errors.append("reference_date column does not match file name")
if ref not in allowed("reference_date"):
    errors.append(f"reference date {ref} not open in tasks.json")
for k in ["location", "horizon", "target", "target_end_date"]:
    bad = set(df[k]) - allowed(k)
    if bad:
        errors.append(f"invalid {k}: {sorted(bad)[:5]}")
ted = (pd.to_datetime(df.reference_date) + pd.to_timedelta(df.horizon.astype(int) * 7, unit="D")).dt.strftime("%Y-%m-%d")
if (ted != df.target_end_date).any():
    errors.append("target_end_date != reference_date + 7*horizon")
if set(df.output_type) != {"quantile"}:
    errors.append("only quantile output expected")
v = df.value.astype(float)
if (v < 0).any():
    errors.append("negative values")
if (v != np.round(v)).any():
    errors.append("non-integer values (README asks for integer hospital admission forecasts)")
key = ["location", "horizon", "target"]
for (loc, h, tg), g in df.groupby(key):
    lv = sorted(float(x) for x in g.output_type_id)
    if lv != sorted(qlev):
        errors.append(f"{loc} h{h}: quantile levels differ from the required 23")
        break
    g = g.assign(t=g.output_type_id.astype(float), v=g.value.astype(float)).sort_values("t")
    if (np.diff(g.v) < 0).any():
        errors.append(f"{loc} h{h}: quantiles decrease")
        break
if df.duplicated(key + ["output_type", "output_type_id"]).any():
    errors.append("duplicate rows")

# submission window (relative to reference date, US/Eastern)
win = rnd.get("submissions_due", {})
r = date.fromisoformat(ref)
print(f"submission window: {r + timedelta(days=win.get('start', 0))} to {r + timedelta(days=win.get('end', 0))} (US/Eastern)")
print(f"rows: {len(df)}, locations: {df.location.nunique()}, horizons: {sorted(df.horizon.astype(int).unique())}")
print("ERRORS:\n  " + "\n  ".join(errors) if errors else "all local checks passed")
sys.exit(1 if errors else 0)
