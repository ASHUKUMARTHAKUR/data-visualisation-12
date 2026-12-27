from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
PROC = Path("data/processed")

audit = pd.read_csv(RAW / "audit_trips.csv", dtype=str, keep_default_na=False)
audit["trip_id"] = audit["trip_id"].astype("string").str.strip()

trips = pd.read_parquet(PROC / "trips_clean.parquet", columns=["trip_id", "bad_gps"])
trips["trip_id"] = trips["trip_id"].astype("string").str.strip()

dup_tids = int(trips["trip_id"].duplicated().sum())
print(f"trips_clean duplicate trip_ids: {dup_tids:,}")
if dup_tids > 0:
    trips = trips.groupby("trip_id", as_index=False)["bad_gps"].max()

merged = audit.merge(trips, on="trip_id", how="left")
missing = int(merged["bad_gps"].isna().sum())
print(f"audit_trips rows={len(audit):,}, missing matches={missing:,}")
if missing > 0:
    raise ValueError(f"{missing} audit trip_ids not found in trips_clean!")

out = pd.DataFrame({
    "id": "B_" + merged["trip_id"].astype(str),
    "value": merged["bad_gps"].astype(int),
})
out.to_csv(PROC / "part_b_predictions.csv", index=False)

flagged = int(out["value"].sum())
print(f"Part B flagged bad GPS: {flagged:,} / {len(out):,} ({flagged / len(out) * 100:.3f}%)")
print("DONE 03_part_b_gps_audit.py")
