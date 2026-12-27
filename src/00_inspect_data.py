import json
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
lines = []

def log(text=""):
    print(text)
    lines.append(str(text))

log("=== 1. SAMPLE SUBMISSION ===")
samp = pd.read_csv(RAW / "sample_submission.csv")
log(f"shape={samp.shape}, cols={list(samp.columns)}")
log(samp.head(3).to_string(index=False))
log(samp.tail(3).to_string(index=False))

log("\n=== 2. AUDIT TRIPS ===")
audit = pd.read_csv(RAW / "audit_trips.csv", dtype=str, keep_default_na=False)
log(f"shape={audit.shape}, cols={list(audit.columns)}")
log(audit.head(3).to_string(index=False))

log("\n=== 3. SURGE MODEL ===")
surge = pd.read_csv(RAW / "surge_model.csv")
log(f"shape={surge.shape}, cols={list(surge.columns)}")
log(surge.dtypes.to_string())
log(surge.head(3).to_string(index=False))
log("nulls:\n" + surge.isna().sum().to_string())

log("\n=== 4. ZONES JSON ===")
with open(RAW / "zones.json", encoding="utf-8") as f:
    zones = json.load(f)
log(f"type={type(zones).__name__}, len={len(zones)}")
log(json.dumps(zones[:2] if isinstance(zones, list) else {k: zones[k] for k in list(zones)[:2]}, indent=2)[:1500])

log("\n=== 5. DRIVERS JSON ===")
with open(RAW / "drivers.json", encoding="utf-8") as f:
    drivers = json.load(f)
log(f"type={type(drivers).__name__}, len={len(drivers)}")
log(json.dumps(drivers[:1] if isinstance(drivers, list) else {k: drivers[k] for k in list(drivers)[:1]}, indent=2)[:1500])

log("\n=== 6. WEATHER_EVENTS.XLSX ===")
xl = pd.ExcelFile(RAW / "weather_events.xlsx")
log(f"sheets={xl.sheet_names}")
for sh in xl.sheet_names:
    df_sh = xl.parse(sh)
    log(f"--- Sheet: {sh} | shape={df_sh.shape} | cols={list(df_sh.columns)} ---")
    log(df_sh.head(3).to_string(index=False))
    log(df_sh.tail(2).to_string(index=False))

log("\n=== 7. TRIPS.CSV (RAW CHECK) ===")
head = pd.read_csv(RAW / "trips.csv", nrows=5, dtype=str, keep_default_na=False)
log(f"cols={list(head.columns)}")
log(head.to_string(index=False))

pay = pd.read_csv(RAW / "trips.csv", usecols=["payment_type"], dtype=str, keep_default_na=False)["payment_type"]
log(f"total_rows={len(pay)}")
log("payment_type raw value_counts:")
log(pay.value_counts().to_string())

chk_cols = ["pickup_time", "dropoff_time", "fare", "zone_id", "distance_km", "driver_id", "pickup_lat"]
samp_t = pd.read_csv(RAW / "trips.csv", nrows=50000, usecols=chk_cols, dtype=str, keep_default_na=False)
log("\nSample non-numeric / missing-like tokens (first 50k rows):")
for c in ["fare", "zone_id", "distance_km", "driver_id", "pickup_lat"]:
    bad = samp_t[c].value_counts()
    if c in ("fare", "distance_km", "pickup_lat"):
        num_ok = pd.to_numeric(samp_t[c], errors="coerce").notna()
        non_num = samp_t.loc[~num_ok, c].value_counts().head(10)
        log(f"  {c}: non-numeric -> {non_num.to_dict()}")
    else:
        log(f"  {c}: empty/weird -> {bad[bad.index.isin(['', ' ', 'N/A', 'n/a', '?', 'NA', 'NULL', 'null', 'None'])].to_dict()}, nunique={samp_t[c].nunique()}")
log("Sample pickup_time formats:")
log(samp_t["pickup_time"].head(12).to_string(index=False))

log("\n=== 8. QUESTIONS.CSV (ALL) ===")
qs = pd.read_csv(RAW / "questions.csv", dtype=str, keep_default_na=False)
log(f"shape={qs.shape}, cols={list(qs.columns)}")
log(qs.to_string(index=False))

Path("outputs").mkdir(exist_ok=True)
Path("outputs/inspect_report.txt").write_text("\n".join(lines), encoding="utf-8")
log("\nSaved to outputs/inspect_report.txt")
